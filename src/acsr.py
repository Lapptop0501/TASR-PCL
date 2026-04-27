import torch
import torch.nn as nn


def _ensure_3d(sequence):
    if sequence.dim() == 2:
        return sequence.unsqueeze(0), True
    if sequence.dim() == 3:
        return sequence, False
    raise ValueError(f"Expected a 2D or 3D tensor, got shape={tuple(sequence.shape)}")


def _default_mask(sequence):
    return torch.ones(
        sequence.size(0),
        sequence.size(1),
        device=sequence.device,
        dtype=torch.bool,
    )


def _masked_mean(sequence, mask):
    denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    return (sequence * mask.unsqueeze(-1)).sum(dim=1) / denom


def _masked_std(sequence, mask, mean):
    diff_sq = (sequence - mean.unsqueeze(1)).pow(2) * mask.unsqueeze(-1)
    denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    return torch.sqrt(diff_sq.sum(dim=1) / denom + 1e-6)


class AttentiveStatisticsPooling(nn.Module):
    """
    Attention-weighted mean and standard-deviation pooling conditioned on
    the final dialogue state.
    """

    def __init__(
        self,
        input_dim,
        attention_channels=128,
        global_context=False,
        dropout=0.0,
        use_anchor_query=True,
        std_weight=1.0,
        recency_bias_scale=0.0,
        use_adaptive_recency=False,
        recency_gate_bias=0.0,
        attention_temperature=1.0,
        use_adaptive_temperature=False,
        temperature_min=0.7,
        temperature_max=1.3,
        temperature_gate_bias=0.0,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.attention_channels = int(attention_channels)
        self.global_context = bool(global_context)
        self.use_anchor_query = bool(use_anchor_query)
        self.std_weight = float(std_weight)
        self.recency_bias_scale = float(recency_bias_scale)
        self.use_adaptive_recency = bool(use_adaptive_recency)
        self.attention_temperature = float(attention_temperature)
        self.use_adaptive_temperature = bool(use_adaptive_temperature)
        self.temperature_min = float(temperature_min)
        self.temperature_max = float(temperature_max)

        attention_input_dim = self.input_dim
        if self.global_context:
            attention_input_dim += self.input_dim * 2
        if self.use_anchor_query:
            attention_input_dim += self.input_dim

        self.attention_mlp = nn.Sequential(
            nn.Linear(attention_input_dim, self.attention_channels),
            nn.Tanh(),
            nn.Dropout(dropout),
        )
        self.attention_vector = nn.Linear(self.attention_channels, 1)
        if self.use_adaptive_recency:
            self.recency_gate = nn.Linear(self.input_dim, 1)
            nn.init.zeros_(self.recency_gate.weight)
            nn.init.constant_(self.recency_gate.bias, recency_gate_bias)
        else:
            self.recency_gate = None
        if self.use_adaptive_temperature:
            self.temperature_gate = nn.Linear(self.input_dim, 1)
            nn.init.zeros_(self.temperature_gate.weight)
            nn.init.constant_(self.temperature_gate.bias, temperature_gate_bias)
        else:
            self.temperature_gate = None

    def forward(self, sequence, anchor=None, mask=None, return_probe=False):
        sequence, squeezed = _ensure_3d(sequence)
        if mask is None:
            mask = _default_mask(sequence)
        mask = mask.to(sequence.device).bool()

        if anchor is None:
            anchor = sequence[:, -1, :]
        elif anchor.dim() == 1:
            anchor = anchor.unsqueeze(0)

        attention_inputs = [sequence]
        if self.global_context:
            global_mean = _masked_mean(sequence, mask.float())
            global_std = _masked_std(sequence, mask.float(), global_mean)
            attention_inputs.append(global_mean.unsqueeze(1).expand(-1, sequence.size(1), -1))
            attention_inputs.append(global_std.unsqueeze(1).expand(-1, sequence.size(1), -1))
        if self.use_anchor_query:
            attention_inputs.append(anchor.unsqueeze(1).expand(-1, sequence.size(1), -1))

        attention_tensor = torch.cat(attention_inputs, dim=-1)
        logits = self.attention_vector(self.attention_mlp(attention_tensor)).squeeze(-1)

        recency_gate = torch.ones(sequence.size(0), device=sequence.device, dtype=sequence.dtype)
        if self.use_adaptive_recency:
            recency_gate = torch.sigmoid(self.recency_gate(anchor)).squeeze(-1)
        if self.recency_bias_scale != 0.0:
            recency_positions = torch.linspace(
                0.0,
                1.0,
                steps=sequence.size(1),
                device=sequence.device,
                dtype=sequence.dtype,
            ).unsqueeze(0)
            logits = logits + self.recency_bias_scale * recency_gate.unsqueeze(-1) * recency_positions

        temperature = torch.full(
            (sequence.size(0),),
            fill_value=self.attention_temperature,
            device=sequence.device,
            dtype=sequence.dtype,
        )
        temperature_gate = torch.ones(sequence.size(0), device=sequence.device, dtype=sequence.dtype)
        if self.use_adaptive_temperature:
            temperature_gate = torch.sigmoid(self.temperature_gate(anchor)).squeeze(-1)
            temperature = self.temperature_min + temperature_gate * (self.temperature_max - self.temperature_min)
        temperature = temperature.clamp(min=1e-3)
        logits = logits / temperature.unsqueeze(-1)

        logits = logits.masked_fill(~mask, -1e4)

        weights = torch.softmax(logits, dim=-1)
        weights = weights * mask.float()
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        mean = torch.bmm(weights.unsqueeze(1), sequence).squeeze(1)
        centered = sequence - mean.unsqueeze(1)
        variance = torch.bmm(weights.unsqueeze(1), centered.pow(2)).squeeze(1)
        std = torch.sqrt(variance + 1e-6)

        lengths = mask.sum(dim=-1).float()
        std_scale = ((lengths - 1.0).clamp(min=0.0) / lengths.clamp(min=1.0)).unsqueeze(-1)
        std = std * std_scale * self.std_weight

        pooled = torch.cat([mean, std], dim=-1)
        if not return_probe:
            if squeezed:
                return pooled.squeeze(0), {}
            return pooled, {}

        entropy = -(weights * torch.log(weights.clamp(min=1e-8))).sum(dim=-1)
        probe = {
            "effective_steps": lengths.detach(),
            "std_scale": std_scale.squeeze(-1).detach(),
            "attention_entropy": entropy.detach(),
            "attention_max": weights.max(dim=-1).values.detach(),
            "attention_argmax": weights.argmax(dim=-1).detach(),
            "recency_gate": recency_gate.detach(),
            "temperature": temperature.detach(),
            "temperature_gate": temperature_gate.detach(),
            "tail_attention_mass": (
                weights
                * torch.linspace(
                    0.0,
                    1.0,
                    steps=sequence.size(1),
                    device=sequence.device,
                    dtype=weights.dtype,
                ).unsqueeze(0)
            ).sum(dim=-1).detach(),
        }
        if squeezed:
            pooled = pooled.squeeze(0)
            probe = {key: value.squeeze(0) for key, value in probe.items()}
        return pooled, probe


class ACSR(nn.Module):
    """
    Anchor-Calibrated Statistical Readout.

    ACSR keeps the final dialogue state as the anchor and injects a
    statistics-based summary through a conservative residual gate.
    """

    def __init__(
        self,
        hidden_dim,
        attention_channels=128,
        global_context=False,
        dropout=0.0,
        residual_alpha=0.5,
        suffix_len=0,
        use_anchor_query=True,
        gate_bias=-2.0,
        std_weight=1.0,
        use_dual_span=False,
        context_gate_bias=1.0,
        recency_bias_scale=0.0,
        use_adaptive_recency=False,
        recency_gate_bias=0.0,
        attention_temperature=1.0,
        use_adaptive_temperature=False,
        temperature_min=0.7,
        temperature_max=1.3,
        temperature_gate_bias=0.0,
        length_gate_power=0.5,
        enabled=True,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.residual_alpha = float(residual_alpha)
        self.suffix_len = int(suffix_len)
        self.use_dual_span = bool(use_dual_span)
        self.length_gate_power = float(length_gate_power)
        self.enabled = bool(enabled)
        self.pool = AttentiveStatisticsPooling(
            input_dim=self.hidden_dim,
            attention_channels=attention_channels,
            global_context=global_context,
            dropout=dropout,
            use_anchor_query=use_anchor_query,
            std_weight=std_weight,
            recency_bias_scale=recency_bias_scale,
            use_adaptive_recency=use_adaptive_recency,
            recency_gate_bias=recency_gate_bias,
            attention_temperature=attention_temperature,
            use_adaptive_temperature=use_adaptive_temperature,
            temperature_min=temperature_min,
            temperature_max=temperature_max,
            temperature_gate_bias=temperature_gate_bias,
        )
        self.pool_projection = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.context_gate = nn.Linear(self.hidden_dim * 3, 1)
        nn.init.zeros_(self.context_gate.weight)
        nn.init.constant_(self.context_gate.bias, context_gate_bias)
        self.gate_linear = nn.Linear(self.hidden_dim * 2, 1)
        nn.init.zeros_(self.gate_linear.weight)
        nn.init.constant_(self.gate_linear.bias, gate_bias)
        self.last_probe = {}

    def _slice_sequence(self, sequence):
        if self.suffix_len <= 0:
            return sequence
        keep = min(self.suffix_len, sequence.size(0))
        return sequence[-keep:]

    def forward(self, sequence, return_probe=False):
        if sequence.dim() != 2:
            raise ValueError(f"Expected [steps, hidden], got shape={tuple(sequence.shape)}")

        anchor = sequence[-1]
        local_sequence = self._slice_sequence(sequence)
        global_sequence = sequence

        if not self.enabled:
            probe = {
                "enabled": False,
                "pool_seq_len": int(local_sequence.size(0)),
                "gate": 0.0,
                "context_mix_gate": 1.0,
                "shift_norm": 0.0,
            }
            self.last_probe = probe
            return anchor, probe

        local_stats, local_probe = self.pool(
            local_sequence,
            anchor=anchor,
            return_probe=return_probe,
        )
        local_repr = self.pool_projection(local_stats)

        if self.use_dual_span:
            global_stats, global_probe = self.pool(
                global_sequence,
                anchor=anchor,
                return_probe=return_probe,
            )
            global_repr = self.pool_projection(global_stats)
            context_gate_input = torch.cat([anchor, local_repr, global_repr], dim=-1)
            context_mix_gate = torch.sigmoid(self.context_gate(context_gate_input)).squeeze(-1)
            pooled_repr = context_mix_gate * local_repr + (1.0 - context_mix_gate) * global_repr
        else:
            global_probe = {}
            context_mix_gate = torch.ones((), device=sequence.device)
            pooled_repr = local_repr

        length_gate = torch.ones((), device=sequence.device, dtype=anchor.dtype)
        if self.length_gate_power > 0.0:
            effective_steps = max(int(local_sequence.size(0)), 1)
            base_gate = max(0.0, (float(effective_steps) - 1.0) / float(effective_steps))
            length_gate = torch.tensor(
                base_gate ** self.length_gate_power,
                device=sequence.device,
                dtype=anchor.dtype,
            )

        gate_input = torch.cat([anchor, pooled_repr], dim=-1)
        gate = torch.sigmoid(self.gate_linear(gate_input)).squeeze(-1) * length_gate
        output = anchor + self.residual_alpha * gate * (pooled_repr - anchor)

        if not return_probe:
            self.last_probe = {}
            return output, {}

        shift_norm = torch.norm(output - anchor, p=2).detach()
        probe = {
            "enabled": True,
            "pool_seq_len": int(local_sequence.size(0)),
            "global_pool_len": int(global_sequence.size(0)),
            "gate": float(gate.detach().cpu().item()),
            "length_gate": float(length_gate.detach().cpu().item()),
            "context_mix_gate": float(context_mix_gate.detach().cpu().item()),
            "shift_norm": float(shift_norm.cpu().item()),
        }
        probe.update(
            {
                key: float(value.cpu().item()) if value.numel() == 1 else value.cpu().tolist()
                for key, value in local_probe.items()
            }
        )
        if global_probe:
            probe.update(
                {
                    f"global_{key}": float(value.cpu().item()) if value.numel() == 1 else value.cpu().tolist()
                    for key, value in global_probe.items()
                }
            )
        self.last_probe = probe
        return output, probe
