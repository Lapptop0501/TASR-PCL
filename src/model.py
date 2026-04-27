import torch
import torch.nn as nn
from transformers import AutoModel

from src.acsr import ACSR
from src.common import map_sequence, target_cl
from src.srte import SRTE
from src.tcbae import TCBAE


class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        self.scale = hidden_dim ** -0.5

    def forward(self, query, keys, values):
        if query.dim() == 1:
            query = query.unsqueeze(0)
        query = self.query_proj(query)
        keys = self.key_proj(keys)
        values = self.value_proj(values)
        attn_scores = torch.matmul(query, keys.transpose(-2, -1)) * self.scale
        attn_weights = torch.softmax(attn_scores, dim=-1)
        output = torch.matmul(attn_weights, values)
        return output.squeeze(0) if output.size(0) == 1 else output


class SSE(nn.Module):
    def __init__(self, hidden_dim=768):
        super().__init__()
        self.linear_intra = nn.Linear(hidden_dim * 2, hidden_dim)
        self.linear_inter = nn.Linear(hidden_dim, hidden_dim)
        self.attention_intra = Attention(hidden_dim)
        self.attention_inter = Attention(hidden_dim)

    def forward(self, utterances, speakers):
        device = utterances.device
        speakers = torch.tensor(map_sequence(speakers), device=device)
        state_list = []
        last_speaker_idx = {}
        for idx in range(len(speakers)):
            speaker_id = speakers[idx].item()
            if speaker_id not in last_speaker_idx:
                state_list.append(utterances[idx])
            else:
                prev_idx = last_speaker_idx[speaker_id]
                intra_input = torch.cat((state_list[prev_idx], utterances[idx]), dim=-1)
                intra_query = self.linear_intra(intra_input)
                context = utterances[: idx + 1]
                intra_state = self.attention_intra(intra_query, context, context)

                inter_query = self.linear_inter(utterances[idx])
                if idx > prev_idx:
                    keys = torch.stack([state_list[j] for j in range(prev_idx, idx)])
                else:
                    keys = utterances[idx].unsqueeze(0)
                inter_state = (
                    self.attention_inter(inter_query, keys, keys)
                    if len(keys) > 0
                    else torch.zeros_like(inter_query)
                )
                state_list.append(intra_state + inter_state)
            last_speaker_idx[speaker_id] = idx
        return torch.stack(state_list)


class TASRPCLModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.pcl_alpha = float(config.pcl_alpha)
        self.pcl_loss_scale = float(getattr(config, "pcl_loss_scale", 1.0))
        self.enable_probe = bool(getattr(config, "enable_probe", False))

        self.bert = AutoModel.from_pretrained(config.bert_dir)
        self.hidden_size = int(getattr(config, "hidden_size", self.bert.config.hidden_size))
        self.gru = nn.GRU(
            input_size=self.hidden_size,
            hidden_size=config.gru_hidden,
            num_layers=config.gru_layer,
            batch_first=True,
        )
        self.fc = nn.Linear(config.gru_hidden, config.num_classes)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=float(getattr(config, "label_smoothing", 0.0)))
        self.sse = SSE(hidden_dim=config.gru_hidden)

        self.tcbae = TCBAE(
            hidden_size=self.hidden_size,
            score_mode=str(getattr(config, "tcbae_score_mode", "tri_linear")),
            use_c2q=bool(getattr(config, "tcbae_use_c2q", True)),
            use_q2c=bool(getattr(config, "tcbae_use_q2c", False)),
            dropout=float(getattr(config, "tcbae_dropout", 0.1)),
            residual_alpha=float(getattr(config, "tcbae_residual_alpha", 0.45)),
            readout_mode=str(getattr(config, "tcbae_readout_mode", "mean_pool")),
            mask_token_id=int(getattr(config, "tcbae_mask_token_id", 103)),
        )
        self.srte = SRTE(
            hidden_dim=config.gru_hidden,
            max_speakers=int(getattr(config, "srte_max_speakers", 6)),
            num_bases=int(getattr(config, "srte_num_bases", 4)),
            num_layers=int(getattr(config, "srte_layers", 2)),
            window_past=int(getattr(config, "srte_window_past", 2)),
            window_future=int(getattr(config, "srte_window_future", 1)),
            dropout=float(getattr(config, "srte_dropout", 0.1)),
            residual_alpha=float(getattr(config, "srte_residual_alpha", 0.5)),
            density_target=float(getattr(config, "srte_density_target", 0.82)),
            min_window=int(getattr(config, "srte_min_window", 1)),
            distance_decay=float(getattr(config, "srte_distance_decay", 0.8)),
            edge_dropout=float(getattr(config, "srte_edge_dropout", 0.0)),
        )
        self.acsr = ACSR(
            hidden_dim=config.gru_hidden,
            attention_channels=int(getattr(config, "acsr_attention_channels", 128)),
            global_context=bool(getattr(config, "acsr_global_context", False)),
            residual_alpha=float(getattr(config, "acsr_residual_alpha", 0.38)),
            dropout=float(getattr(config, "acsr_dropout", 0.0)),
            suffix_len=int(getattr(config, "acsr_suffix_len", 2)),
            use_anchor_query=bool(getattr(config, "acsr_use_anchor_query", True)),
            gate_bias=float(getattr(config, "acsr_gate_bias", -1.6)),
            std_weight=float(getattr(config, "acsr_std_weight", 1.0)),
            use_dual_span=bool(getattr(config, "acsr_use_dual_span", False)),
            context_gate_bias=float(getattr(config, "acsr_context_gate_bias", 1.0)),
            recency_bias_scale=float(getattr(config, "acsr_recency_bias_scale", 0.25)),
            use_adaptive_recency=bool(getattr(config, "acsr_use_adaptive_recency", True)),
            recency_gate_bias=float(getattr(config, "acsr_recency_gate_bias", 0.1)),
            attention_temperature=float(getattr(config, "acsr_attention_temperature", 1.0)),
            use_adaptive_temperature=bool(getattr(config, "acsr_use_adaptive_temperature", False)),
            temperature_min=float(getattr(config, "acsr_temperature_min", 0.7)),
            temperature_max=float(getattr(config, "acsr_temperature_max", 1.3)),
            temperature_gate_bias=float(getattr(config, "acsr_temperature_gate_bias", 0.0)),
            length_gate_power=float(getattr(config, "acsr_length_gate_power", 0.6)),
            enabled=True,
        )
        self.last_probe = {}

    def _build_probe_header(self):
        return {
            "enable_probe": bool(self.enable_probe),
            "active_modules": {"tcbae": True, "srte": True, "acsr": True},
            "tcbae": {
                "dialogue_count": 0,
                "utterance_count": 0,
                "valid_token_count": 0,
                "target_token_count": 0,
                "span_fallback_count": 0,
                "mean_c2q_peak": 0.0,
                "mean_q2c_peak": 0.0,
                "mean_gate": 0.0,
                "mean_mask_position": 0.0,
            },
            "srte": {
                "dialogue_count": 0,
                "total_nodes": 0,
                "total_edges": 0,
                "avg_edge_density": 0.0,
                "max_speaker_count_local": 0,
                "max_unique_relation_types": 0,
            },
            "acsr": {
                "dialogue_count": 0,
                "mean_dialogue_len": 0.0,
                "mean_attn_entropy": 0.0,
                "mean_attn_peak": 0.0,
                "mean_tail_attention_mass": 0.0,
                "mean_recency_gate": 0.0,
                "mean_attention_temperature": 0.0,
                "mean_temperature_gate": 0.0,
                "mean_gate": 0.0,
                "mean_context_mix_gate": 0.0,
                "mean_shift_norm": 0.0,
                "mean_std_scale": 0.0,
            },
        }

    def _encode_utterances(self, encoder_output, input_ids, input_masks, target_idx, dia_id, start, end, probe_acc):
        utterance_vectors, local_probe = self.tcbae(
            token_states=encoder_output[start:end],
            token_mask=input_masks[start:end],
            input_ids=input_ids[start:end],
            target_spans=target_idx[dia_id],
            return_probe=self.enable_probe,
        )
        if self.enable_probe:
            probe_acc["tcbae"]["dialogue_count"] += 1
            probe_acc["tcbae"]["utterance_count"] += int(local_probe.get("utterance_count", 0.0))
            probe_acc["tcbae"]["valid_token_count"] += int(local_probe.get("valid_token_count", 0.0))
            probe_acc["tcbae"]["target_token_count"] += int(local_probe.get("target_token_count", 0.0))
            probe_acc["tcbae"]["span_fallback_count"] += int(local_probe.get("span_fallback_count", 0.0))
            probe_acc["tcbae"]["mean_c2q_peak"] += float(local_probe.get("mean_c2q_peak", 0.0))
            probe_acc["tcbae"]["mean_q2c_peak"] += float(local_probe.get("mean_q2c_peak", 0.0))
            probe_acc["tcbae"]["mean_gate"] += float(local_probe.get("mean_gate", 0.0))
            probe_acc["tcbae"]["mean_mask_position"] += float(local_probe.get("mean_mask_position", 0.0))
        return utterance_vectors

    def _refine_graph(self, sequence_states, speakers, probe_acc):
        refined_states, graph_probe = self.srte(
            sequence_states,
            speakers,
            probe=self.enable_probe,
        )
        if self.enable_probe:
            probe_acc["srte"]["dialogue_count"] += 1
            probe_acc["srte"]["total_nodes"] += int(graph_probe.get("node_count", 0))
            probe_acc["srte"]["total_edges"] += int(graph_probe.get("edge_count", 0))
            probe_acc["srte"]["avg_edge_density"] += float(graph_probe.get("edge_density", 0.0))
            probe_acc["srte"]["max_speaker_count_local"] = max(
                probe_acc["srte"]["max_speaker_count_local"],
                int(graph_probe.get("speaker_count_local", 0)),
            )
            probe_acc["srte"]["max_unique_relation_types"] = max(
                probe_acc["srte"]["max_unique_relation_types"],
                int(graph_probe.get("unique_relation_types", 0)),
            )
        return refined_states

    def _readout_dialogue(self, dialogue_states, probe_acc):
        stance_vector, local_probe = self.acsr(dialogue_states, return_probe=self.enable_probe)
        if self.enable_probe:
            probe_acc["acsr"]["dialogue_count"] += 1
            probe_acc["acsr"]["mean_dialogue_len"] += float(local_probe.get("pool_seq_len", 0.0))
            probe_acc["acsr"]["mean_attn_peak"] += float(local_probe.get("attention_max", 0.0))
            probe_acc["acsr"]["mean_attn_entropy"] += float(local_probe.get("attention_entropy", 0.0))
            probe_acc["acsr"]["mean_tail_attention_mass"] += float(local_probe.get("tail_attention_mass", 0.0))
            probe_acc["acsr"]["mean_recency_gate"] += float(local_probe.get("recency_gate", 1.0))
            probe_acc["acsr"]["mean_attention_temperature"] += float(local_probe.get("temperature", 1.0))
            probe_acc["acsr"]["mean_temperature_gate"] += float(local_probe.get("temperature_gate", 1.0))
            probe_acc["acsr"]["mean_gate"] += float(local_probe.get("gate", 0.0))
            probe_acc["acsr"]["mean_context_mix_gate"] += float(local_probe.get("context_mix_gate", 1.0))
            probe_acc["acsr"]["mean_shift_norm"] += float(local_probe.get("shift_norm", 0.0))
            probe_acc["acsr"]["mean_std_scale"] += float(local_probe.get("std_scale", 0.0))
        return stance_vector

    def _finalize_probe(self, probe_acc):
        if not self.enable_probe:
            self.last_probe = {
                "enable_probe": False,
                "active_modules": {"tcbae": True, "srte": True, "acsr": True},
            }
            return

        for key in ("tcbae", "srte", "acsr"):
            dialogue_count = probe_acc[key]["dialogue_count"]
            if dialogue_count <= 0:
                continue
            if key == "tcbae":
                probe_acc[key]["mean_c2q_peak"] /= float(dialogue_count)
                probe_acc[key]["mean_q2c_peak"] /= float(dialogue_count)
                probe_acc[key]["mean_gate"] /= float(dialogue_count)
                probe_acc[key]["mean_mask_position"] /= float(dialogue_count)
            elif key == "srte":
                probe_acc[key]["avg_edge_density"] /= float(dialogue_count)
            else:
                probe_acc[key]["mean_dialogue_len"] /= float(dialogue_count)
                probe_acc[key]["mean_attn_entropy"] /= float(dialogue_count)
                probe_acc[key]["mean_attn_peak"] /= float(dialogue_count)
                probe_acc[key]["mean_tail_attention_mass"] /= float(dialogue_count)
                probe_acc[key]["mean_recency_gate"] /= float(dialogue_count)
                probe_acc[key]["mean_attention_temperature"] /= float(dialogue_count)
                probe_acc[key]["mean_temperature_gate"] /= float(dialogue_count)
                probe_acc[key]["mean_gate"] /= float(dialogue_count)
                probe_acc[key]["mean_context_mix_gate"] /= float(dialogue_count)
                probe_acc[key]["mean_shift_norm"] /= float(dialogue_count)
                probe_acc[key]["mean_std_scale"] /= float(dialogue_count)
        self.last_probe = probe_acc

    def forward(self, **kwargs):
        input_ids = kwargs["input_ids"]
        input_masks = kwargs["input_masks"]
        input_segments = kwargs["input_segments"]
        speakers = kwargs["speakers"]
        label = kwargs["label"]
        dialogue_indices = kwargs["dia_idx"]
        target_idx = kwargs["target_idx"]
        targets = kwargs["target"]

        encoder_output = self.bert(
            input_ids=input_ids,
            attention_mask=input_masks,
            token_type_ids=input_segments,
        ).last_hidden_state
        probe_acc = self._build_probe_header()

        dialogue_states_for_pcl = []
        stance_vectors = []
        for dia_id, (start, end) in enumerate(dialogue_indices):
            utterance_vectors = self._encode_utterances(
                encoder_output,
                input_ids,
                input_masks,
                target_idx,
                dia_id,
                start,
                end,
                probe_acc,
            )
            gru_output, _ = self.gru(utterance_vectors.unsqueeze(0))
            gru_output = gru_output.squeeze(0)
            refined_states = self._refine_graph(gru_output, speakers[dia_id], probe_acc)
            speaker_states = self.sse(refined_states, speakers[dia_id])
            dialogue_states_for_pcl.append(speaker_states)
            stance_vectors.append(self._readout_dialogue(speaker_states, probe_acc))

        self._finalize_probe(probe_acc)
        stance_vectors = torch.stack(stance_vectors)
        logits = self.fc(stance_vectors)
        ce_loss = self.criterion(logits, label)
        target_contrastive_loss = target_cl(dialogue_states_for_pcl, targets, self.config)
        loss = ce_loss + (self.pcl_alpha * self.pcl_loss_scale) * target_contrastive_loss
        return loss, logits, label
