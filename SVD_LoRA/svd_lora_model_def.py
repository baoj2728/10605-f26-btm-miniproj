"""
model_def.py for Top-1 Causal-EMA Routed SVD-LoRA (4 experts, rank 128).
Total params: ~200M (limit 300M). Active params/token: ~142.4M (limit 150M).
"""

import os
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

import gpt  # code/gpt.py (put on sys.path by create_submission.py)


@dataclass
class SVDLoRAConfig(gpt.Config):
    n_experts: int = 4
    lora_rank: int = 128
    ema_alpha: float = 0.9  # causal smoothing factor for router logits


class RoutedLoRALinear(nn.Module):
    """Base nn.Linear + Top-1 sparse-dispatched LoRA adapters for 4 experts."""

    def __init__(self, in_features: int, out_features: int, n_experts: int, rank: int, bias: bool = True):
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=bias)
        # Stored as [E, rank, in] and [E, out, rank] so each expert slice is contiguous
        self.lora_A = nn.Parameter(torch.zeros(n_experts, rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(n_experts, out_features, rank))
        self.n_experts = n_experts

    def forward(self, x: torch.Tensor, expert_ids: torch.Tensor, ste_scale: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        B, T, _ = x.shape
        x_flat = x.reshape(B * T, -1)
        out_flat = out.reshape(B * T, -1)
        ids_flat = expert_ids.reshape(B * T)
        scale_flat = ste_scale.reshape(B * T, 1)

        # Sparse token dispatch: only run matmuls for tokens assigned to expert k
        for k in range(self.n_experts):
            idx = (ids_flat == k).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            xk = x_flat.index_select(0, idx)
            # (N_k, in) @ (in, r) @ (r, out)
            hk = F.linear(xk, self.lora_A[k])
            dk = F.linear(hk, self.lora_B[k]) * scale_flat.index_select(0, idx)
            out_flat.index_add_(0, idx, dk.to(out_flat.dtype))

        return out_flat.view(B, T, -1)


class CausalEMARouter(nn.Module):
    """Per-block causal router with vectorized exponential moving average smoothing."""

    def __init__(self, n_embd: int, n_experts: int, block_size: int, alpha: float):
        super().__init__()
        self.gate = nn.Linear(n_embd, n_experts)
        # Precompute normalized lower-triangular causal EMA weights: W[t, s] ~ alpha^(t - s) for s <= t
        pos = torch.arange(block_size)
        diff = pos[:, None] - pos[None, :]
        mask = diff >= 0
        weights = torch.where(mask, alpha ** diff.clamp(min=0).float(), torch.zeros_like(diff, dtype=torch.float32))
        weights = weights / weights.sum(dim=-1, keepdim=True)
        self.register_buffer("ema_weights", weights, persistent=False)

    def forward(self, x: torch.Tensor):
        # x: [B, T, C]
        T = x.shape[1]
        raw_logits = self.gate(x)  # [B, T, E]
        w = self.ema_weights[:T, :T].to(raw_logits.dtype)
        # Causal smoothing along sequence dimension T
        smoothed_logits = torch.einsum("ts,bse->bte", w, raw_logits)
        probs = F.softmax(smoothed_logits.float(), dim=-1)
        expert_ids = probs.argmax(dim=-1)  # [B, T]
        p_sel = probs.gather(-1, expert_ids.unsqueeze(-1)).squeeze(-1)  # [B, T]
        # Straight-through: exact 1.0 in forward, gradient flows to router in backward
        ste_scale = (1.0 + (p_sel - p_sel.detach())).to(x.dtype)
        return smoothed_logits, expert_ids, ste_scale


class RoutedAttention(nn.Module):
    def __init__(self, config: SVDLoRAConfig):
        super().__init__()
        self.c_attn = RoutedLoRALinear(config.n_embd, 3 * config.n_embd, config.n_experts, config.lora_rank)
        self.c_proj = RoutedLoRALinear(config.n_embd, config.n_embd, config.n_experts, config.lora_rank)
        self.n_head = config.n_head
        self.scale = config.attn_mult / (config.n_embd // config.n_head)

    def forward(self, x, expert_ids, ste_scale):
        B, T, C = x.shape
        qkv = self.c_attn(x, expert_ids, ste_scale)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in qkv.split(C, dim=2))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scale)
        return self.c_proj(y.transpose(1, 2).reshape(B, T, C), expert_ids, ste_scale)


class RoutedMLP(nn.Module):
    def __init__(self, config: SVDLoRAConfig):
        super().__init__()
        self.c_fc = RoutedLoRALinear(config.n_embd, 4 * config.n_embd, config.n_experts, config.lora_rank)
        self.c_proj = RoutedLoRALinear(4 * config.n_embd, config.n_embd, config.n_experts, config.lora_rank)

    def forward(self, x, expert_ids, ste_scale):
        h = F.gelu(self.c_fc(x, expert_ids, ste_scale), approximate="tanh")
        return self.c_proj(h, expert_ids, ste_scale)


class RoutedBlock(nn.Module):
    def __init__(self, config: SVDLoRAConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.router = CausalEMARouter(config.n_embd, config.n_experts, config.block_size, config.ema_alpha)
        self.attn = RoutedAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = RoutedMLP(config)

    def forward(self, x):
        h = self.ln_1(x)
        router_logits, expert_ids, ste_scale = self.router(h)
        x = x + self.attn(h, expert_ids, ste_scale)
        x = x + self.mlp(self.ln_2(x), expert_ids, ste_scale)
        return x, router_logits


class SVDLoRAGPT(nn.Module):
    def __init__(self, config: SVDLoRAConfig):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            wpe=nn.Embedding(config.block_size, config.n_embd),
            h=nn.ModuleList(RoutedBlock(config) for _ in range(config.n_layer)),
            ln_f=nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.transformer.wte.weight  # tied

    def forward(self, idx: torch.Tensor, return_router_logits: bool = False):
        t = self.transformer
        x = t.wte(idx) + t.wpe(torch.arange(idx.shape[1], device=idx.device))
        all_router_logits = [] if return_router_logits else None
        for block in t.h:
            x, r_logits = block(x)
            if return_router_logits:
                all_router_logits.append(r_logits)
        logits = self.lm_head(t.ln_f(x) / self.config.width_mult)
        if return_router_logits:
            return logits, all_router_logits
        return logits


def load_model(directory: str, device: str):
    saved = torch.load(os.path.join(directory, "model.pt"), map_location="cpu", weights_only=True)
    model = SVDLoRAGPT(SVDLoRAConfig(**saved["config"]))
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval()
