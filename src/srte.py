import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common import map_sequence


def build_local_edges(length, window_past, window_future):
    edges = []
    for src in range(length):
        start = 0 if window_past == -1 else max(0, src - window_past)
        end = length - 1 if window_future == -1 else min(length - 1, src + window_future)
        for dst in range(start, end + 1):
            edges.append((src, dst))
    return edges


class BasisRelationConvLayer(nn.Module):
    def __init__(self, hidden_dim, num_relations, num_bases):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_relations = num_relations
        self.num_bases = num_bases
        self.bases = nn.Parameter(torch.empty(num_bases, hidden_dim, hidden_dim))
        self.rel_coeff = nn.Parameter(torch.empty(num_relations, num_bases))
        self.self_loop = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(hidden_dim))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.bases)
        nn.init.xavier_uniform_(self.rel_coeff)
        nn.init.xavier_uniform_(self.self_loop.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x, edge_index, edge_type, edge_weight=None):
        if edge_index.numel() == 0:
            return self.self_loop(x) + self.bias

        src, dst = edge_index
        src_feat = x.index_select(0, src)
        coeff = self.rel_coeff.index_select(0, edge_type)
        basis_messages = torch.einsum("ed,bdh->ebh", src_feat, self.bases)
        messages = torch.einsum("eb,ebh->eh", coeff, basis_messages)
        if edge_weight is not None:
            messages = messages * edge_weight.unsqueeze(-1)

        out = x.new_zeros(x.size(0), self.hidden_dim)
        out.index_add_(0, dst, messages)
        degree = x.new_zeros(x.size(0))
        if edge_weight is None:
            degree.index_add_(0, dst, torch.ones(dst.size(0), device=x.device, dtype=x.dtype))
        else:
            degree.index_add_(0, dst, edge_weight)
        out = out / degree.clamp_min(1.0).unsqueeze(-1)
        return out + self.self_loop(x) + self.bias


class MeanGraphConvLayer(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.neighbor = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.self_loop = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(hidden_dim))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.neighbor.weight)
        nn.init.xavier_uniform_(self.self_loop.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x, edge_index, edge_weight=None):
        if edge_index.numel() == 0:
            return self.self_loop(x) + self.bias

        src, dst = edge_index
        messages = self.neighbor(x.index_select(0, src))
        if edge_weight is not None:
            messages = messages * edge_weight.unsqueeze(-1)
        out = x.new_zeros(x.size(0), x.size(1))
        out.index_add_(0, dst, messages)
        degree = x.new_zeros(x.size(0))
        if edge_weight is None:
            degree.index_add_(0, dst, torch.ones(dst.size(0), device=x.device, dtype=x.dtype))
        else:
            degree.index_add_(0, dst, edge_weight)
        out = out / degree.clamp_min(1.0).unsqueeze(-1)
        return out + self.self_loop(x) + self.bias


class SRTE(nn.Module):
    """
    Speaker-Relation Topology Encoder.

    SRTE builds a local speaker-aware relation graph on top of dialogue
    states and refines the sequence with relation-sensitive propagation.
    """

    def __init__(
        self,
        hidden_dim,
        max_speakers=6,
        num_bases=4,
        num_layers=2,
        window_past=2,
        window_future=1,
        dropout=0.1,
        residual_alpha=0.5,
        density_target=0.82,
        min_window=1,
        distance_decay=0.8,
        edge_dropout=0.0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_speakers = max_speakers
        self.num_bases = num_bases
        self.num_layers = num_layers
        self.window_past = window_past
        self.window_future = window_future
        self.residual_alpha = residual_alpha
        self.density_target = float(density_target)
        self.min_window = int(min_window)
        self.distance_decay = float(distance_decay)
        self.edge_dropout = float(edge_dropout)
        self.num_relations = 2 * (max_speakers ** 2)

        self.relation_layer = BasisRelationConvLayer(
            hidden_dim=hidden_dim,
            num_relations=self.num_relations,
            num_bases=num_bases,
        )
        self.generic_layers = nn.ModuleList(
            MeanGraphConvLayer(hidden_dim) for _ in range(max(0, num_layers - 1))
        )
        self.norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(num_layers))
        self.dropout = nn.Dropout(dropout)
        self.last_probe = {}

    def _edge_density(self, length, window_past, window_future):
        if length <= 0:
            return 0.0
        edge_count = 0
        for src in range(length):
            start = 0 if window_past == -1 else max(0, src - window_past)
            end = length - 1 if window_future == -1 else min(length - 1, src + window_future)
            edge_count += end - start + 1
        return float(edge_count) / float(max(length * length, 1))

    def _resolve_windows(self, length):
        if length <= 1:
            return 0, 0
        if self.window_past == -1 or self.window_future == -1:
            return self.window_past, self.window_future

        window_past = min(int(self.window_past), max(length - 1, 0))
        window_future = min(int(self.window_future), max(length - 1, 0))
        min_window = min(self.min_window, max(length - 1, 0))

        while (window_past > min_window or window_future > min_window) and (
            self._edge_density(length, window_past, window_future) > self.density_target
        ):
            if window_past >= window_future and window_past > min_window:
                window_past -= 1
            elif window_future > min_window:
                window_future -= 1
            else:
                break
        return window_past, window_future

    def _relation_id(self, local_speakers, src, dst):
        src_speaker = local_speakers[src]
        dst_speaker = local_speakers[dst]
        direction = 0 if src < dst else 1
        return ((src_speaker * self.max_speakers) + dst_speaker) * 2 + direction

    def build_graph(self, length, speakers, device):
        local_speakers = map_sequence(list(speakers)[:length])
        speaker_count = max(local_speakers) + 1 if local_speakers else 0
        if speaker_count > self.max_speakers:
            raise ValueError(
                f"Observed {speaker_count} local speakers, exceeds max_speakers={self.max_speakers}."
            )

        resolved_wp, resolved_wf = self._resolve_windows(length)
        edges = build_local_edges(length, resolved_wp, resolved_wf)
        if not edges:
            edge_index = torch.empty(2, 0, dtype=torch.long, device=device)
            edge_type = torch.empty(0, dtype=torch.long, device=device)
            edge_weight = torch.empty(0, dtype=torch.float32, device=device)
        else:
            edge_index = torch.tensor(edges, dtype=torch.long, device=device).t().contiguous()
            edge_type = torch.tensor(
                [self._relation_id(local_speakers, src, dst) for src, dst in edges],
                dtype=torch.long,
                device=device,
            )
            edge_weight = torch.tensor(
                [float(self.distance_decay ** abs(dst - src)) for src, dst in edges],
                dtype=torch.float32,
                device=device,
            )

        probe = {
            "node_count": int(length),
            "edge_count": int(len(edges)),
            "edge_density": float(len(edges) / float(max(length * length, 1))),
            "speaker_count_local": int(speaker_count),
            "unique_relation_types": int(edge_type.unique().numel()) if edge_type.numel() else 0,
            "window_past": int(resolved_wp),
            "window_future": int(resolved_wf),
            "num_layers": int(self.num_layers),
            "num_bases": int(self.num_bases),
            "residual_alpha": float(self.residual_alpha),
            "max_speakers": int(self.max_speakers),
            "density_target": float(self.density_target),
            "distance_decay": float(self.distance_decay),
            "mean_edge_weight": float(edge_weight.mean().detach().cpu().item()) if edge_weight.numel() else 0.0,
        }
        return edge_index, edge_type, edge_weight, probe

    def _apply_residual(self, x, update, norm_layer):
        update = norm_layer(update)
        update = self.dropout(F.gelu(update))
        return x + self.residual_alpha * update

    def forward(self, x, speakers, probe=False):
        edge_index, edge_type, edge_weight, probe_payload = self.build_graph(
            length=x.size(0),
            speakers=speakers,
            device=x.device,
        )
        if self.training and self.edge_dropout > 0.0 and edge_index.numel() > 0:
            keep_mask = torch.rand(edge_index.size(1), device=x.device) > self.edge_dropout
            if not torch.any(keep_mask):
                keep_mask[torch.randint(0, edge_index.size(1), (1,), device=x.device)] = True
            edge_index = edge_index[:, keep_mask]
            edge_type = edge_type[keep_mask]
            edge_weight = edge_weight[keep_mask]
            probe_payload["edge_keep_ratio"] = float(keep_mask.float().mean().detach().cpu().item())
        else:
            probe_payload["edge_keep_ratio"] = 1.0

        h = self._apply_residual(
            x,
            self.relation_layer(x, edge_index, edge_type, edge_weight),
            self.norms[0],
        )
        for idx, layer in enumerate(self.generic_layers, start=1):
            h = self._apply_residual(h, layer(h, edge_index, edge_weight), self.norms[idx])

        self.last_probe = probe_payload if probe else {}
        return h, probe_payload
