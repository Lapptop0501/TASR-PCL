import math
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn


class TCBAE(nn.Module):
    """
    Target-Conditioned Bidirectional Alignment Encoder.

    This module injects target-aware token alignment into utterance
    representations before dialogue-level reasoning begins.
    """

    def __init__(
        self,
        hidden_size: int,
        score_mode: str = "tri_linear",
        use_c2q: bool = True,
        use_q2c: bool = True,
        dropout: float = 0.1,
        residual_alpha: float = 1.0,
        readout_mode: str = "mean_pool",
        mask_token_id: int = 103,
    ):
        super().__init__()
        if score_mode not in {"tri_linear", "dot"}:
            raise ValueError(f"Unsupported score_mode: {score_mode}")
        if readout_mode not in {"mean_pool", "mask_token", "hybrid_gate"}:
            raise ValueError(f"Unsupported readout_mode: {readout_mode}")

        self.hidden_size = int(hidden_size)
        self.score_mode = score_mode
        self.use_c2q = bool(use_c2q)
        self.use_q2c = bool(use_q2c)
        self.residual_alpha = float(residual_alpha)
        self.readout_mode = readout_mode
        self.mask_token_id = int(mask_token_id)

        if self.score_mode == "tri_linear":
            self.tri_linear_c = nn.Linear(hidden_size, 1, bias=False)
            self.tri_linear_q = nn.Linear(hidden_size, 1, bias=False)
            self.tri_linear_cq = nn.Linear(hidden_size, 1, bias=False)

        fuse_parts = 2
        if self.use_c2q:
            fuse_parts += 1
        if self.use_q2c:
            fuse_parts += 1
        self.fuse_proj = nn.Linear(hidden_size * fuse_parts, hidden_size)
        self.dropout = nn.Dropout(dropout)
        if self.readout_mode == "hybrid_gate":
            self.gate_proj = nn.Linear(hidden_size * 4, hidden_size)
            self.candidate_proj = nn.Linear(hidden_size * 3, hidden_size)

    def _safe_span(self, span: Sequence[int], seq_len: int) -> Tuple[int, int]:
        if not span or len(span) < 2:
            return 0, 0
        start = max(0, min(int(span[0]), seq_len))
        end = max(0, min(int(span[1]), seq_len))
        if end < start:
            start, end = end, start
        return start, end

    def _compute_similarity(self, context: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        if self.score_mode == "dot":
            scale = 1.0 / math.sqrt(float(self.hidden_size))
            return torch.matmul(context, query.transpose(0, 1)) * scale

        c_term = self.tri_linear_c(context)
        q_term = self.tri_linear_q(query).transpose(0, 1)
        cq_term = self.tri_linear_cq(context.unsqueeze(1) * query.unsqueeze(0)).squeeze(-1)
        return c_term + q_term + cq_term

    def _select_query_tokens(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        span: Sequence[int],
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        seq_len = context.shape[0]
        start, end = self._safe_span(span, seq_len)
        query = context[start:end]
        query_mask = context_mask[start:end]

        stats = {
            "span_start": float(start),
            "span_end": float(end),
            "span_len": float(max(0, end - start)),
            "span_fallback": 0.0,
        }
        if query.shape[0] == 0 or not torch.any(query_mask):
            fallback_idx = int(max(0, min(seq_len - 1, seq_len - 2)))
            query = context[fallback_idx : fallback_idx + 1]
            query_mask = torch.ones(1, dtype=torch.bool, device=context.device)
            stats["span_fallback"] = 1.0
            stats["span_start"] = float(fallback_idx)
            stats["span_end"] = float(fallback_idx + 1)
            stats["span_len"] = 1.0
        return query, query_mask, stats

    def _reference_anchor(self, context: torch.Tensor) -> torch.Tensor:
        # The prompt template places the stable anchor near the tail.
        if context.shape[0] >= 2:
            return context[-2]
        return context[-1]

    def _mask_position(self, input_ids: torch.Tensor, context_mask: torch.Tensor) -> int:
        mask_hits = torch.nonzero(input_ids == self.mask_token_id, as_tuple=False)
        if mask_hits.numel() > 0:
            return int(mask_hits[0].item())
        valid_positions = torch.nonzero(context_mask, as_tuple=False).view(-1)
        if valid_positions.numel() >= 2:
            return int(valid_positions[-2].item())
        if valid_positions.numel() >= 1:
            return int(valid_positions[-1].item())
        return max(0, input_ids.shape[0] - 1)

    def _readout(
        self,
        context: torch.Tensor,
        fused_tokens: torch.Tensor,
        input_ids: torch.Tensor,
        context_mask: torch.Tensor,
        query: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        anchor = self._reference_anchor(context)
        mask_position = self._mask_position(input_ids, context_mask)
        fused_mask_token = fused_tokens[mask_position]
        query_summary = query.mean(dim=0)

        stats = {
            "mask_position": float(mask_position),
            "gate_mean": 0.0,
        }
        if self.readout_mode == "mean_pool":
            fused_mean = fused_tokens.sum(dim=0) / context_mask.float().sum().clamp(min=1.0)
            utterance_vector = (1.0 - self.residual_alpha) * anchor + self.residual_alpha * fused_mean
            return utterance_vector, stats

        if self.readout_mode == "mask_token":
            utterance_vector = (1.0 - self.residual_alpha) * anchor + self.residual_alpha * fused_mask_token
            return utterance_vector, stats

        gate_input = torch.cat([anchor, fused_mask_token, query_summary, anchor * fused_mask_token], dim=-1)
        gate = torch.sigmoid(self.gate_proj(gate_input))
        candidate_input = torch.cat([fused_mask_token, query_summary, fused_mask_token * query_summary], dim=-1)
        candidate = torch.tanh(self.candidate_proj(candidate_input))
        utterance_vector = anchor + self.residual_alpha * gate * (candidate - anchor)
        stats["gate_mean"] = float(gate.mean().detach().cpu().item())
        return utterance_vector, stats

    def forward(
        self,
        token_states: torch.Tensor,
        token_mask: torch.Tensor,
        input_ids: torch.Tensor,
        target_spans: Sequence[Sequence[int]],
        return_probe: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        utterance_vectors: List[torch.Tensor] = []
        probe = {
            "utterance_count": 0.0,
            "valid_token_count": 0.0,
            "target_token_count": 0.0,
            "span_fallback_count": 0.0,
            "mean_c2q_peak": 0.0,
            "mean_q2c_peak": 0.0,
            "mean_gate": 0.0,
            "mean_mask_position": 0.0,
        }

        dialogue_len = token_states.shape[0]
        eps = 1e-12
        for idx in range(dialogue_len):
            context = token_states[idx]
            context_mask = token_mask[idx].bool()
            span = target_spans[idx] if idx < len(target_spans) else (0, 0)
            query, query_mask, span_stats = self._select_query_tokens(context, context_mask, span)
            similarity = self._compute_similarity(context, query)

            joint_mask = context_mask.unsqueeze(1) & query_mask.unsqueeze(0)
            masked_similarity = similarity.masked_fill(~joint_mask, -1e4)

            if self.use_c2q:
                c2q_attn = torch.softmax(masked_similarity, dim=1)
                c2q_attn = c2q_attn * joint_mask.float()
                c2q_vec = torch.matmul(c2q_attn, query)
                c2q_peak = c2q_attn.max(dim=1).values
                valid_c2q_peak = c2q_peak[context_mask]
                c2q_peak_value = (
                    float(valid_c2q_peak.mean().detach().cpu().item())
                    if valid_c2q_peak.numel() > 0
                    else 0.0
                )
            else:
                query_weight = query_mask.float().unsqueeze(-1)
                query_mean = (query * query_weight).sum(dim=0) / query_weight.sum().clamp(min=1.0)
                c2q_vec = query_mean.unsqueeze(0).expand_as(context)
                c2q_peak_value = 0.0

            if self.use_q2c:
                q2c_logits = masked_similarity.max(dim=1).values
                q2c_logits = q2c_logits.masked_fill(~context_mask, -1e4)
                q2c_attn = torch.softmax(q2c_logits, dim=0)
                q2c_attn = q2c_attn * context_mask.float()
                q2c_attn = q2c_attn / q2c_attn.sum().clamp(min=eps)
                q2c_global = torch.sum(q2c_attn.unsqueeze(-1) * context, dim=0, keepdim=True)
                q2c_vec = q2c_global.expand_as(context)
                q2c_peak_value = float(q2c_attn.max().detach().cpu().item())
            else:
                q2c_vec = torch.zeros_like(context)
                q2c_peak_value = 0.0

            fuse_parts = [context, context * c2q_vec]
            if self.use_c2q:
                fuse_parts.append(c2q_vec)
            if self.use_q2c:
                fuse_parts.append(context * q2c_vec)

            fused_tokens = torch.cat(fuse_parts, dim=-1)
            fused_tokens = self.fuse_proj(fused_tokens)
            fused_tokens = torch.tanh(fused_tokens)
            fused_tokens = self.dropout(fused_tokens)
            fused_tokens = fused_tokens * context_mask.float().unsqueeze(-1)

            utterance_vector, readout_stats = self._readout(
                context=context,
                fused_tokens=fused_tokens,
                input_ids=input_ids[idx],
                context_mask=context_mask,
                query=query,
            )
            utterance_vectors.append(utterance_vector)

            if return_probe:
                probe["utterance_count"] += 1.0
                probe["valid_token_count"] += float(context_mask.sum().detach().cpu().item())
                probe["target_token_count"] += span_stats["span_len"]
                probe["span_fallback_count"] += span_stats["span_fallback"]
                probe["mean_c2q_peak"] += c2q_peak_value
                probe["mean_q2c_peak"] += q2c_peak_value
                probe["mean_gate"] += readout_stats.get("gate_mean", 0.0)
                probe["mean_mask_position"] += readout_stats.get("mask_position", 0.0)

        outputs = torch.stack(utterance_vectors, dim=0)
        if return_probe and probe["utterance_count"] > 0:
            denom = probe["utterance_count"]
            probe["mean_c2q_peak"] /= denom
            probe["mean_q2c_peak"] /= denom
            probe["mean_gate"] /= denom
            probe["mean_mask_position"] /= denom
        return outputs, probe
