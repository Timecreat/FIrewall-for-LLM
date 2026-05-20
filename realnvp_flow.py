"""
RealNVP-поток для плотности P(x) по инженерным признакам L7 (без замены CatBoost).
Обучение только на распределении «типичных» safe-примеров → низкий log p у OOD / странных промптов.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

# Ограничение масштаба s: иначе Σ log_det по стеку coupling разгоняет NLL на первых эпохах.
_REALNVP_MAX_S = 0.42


class AffineCoupling(nn.Module):
    """Одна affine-связка NVP: часть координат неизменна, остальные affine от первых."""

    def __init__(self, dim: int, mask: torch.Tensor, hidden_dim: int):
        super().__init__()
        self.register_buffer("mask", mask.float())
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2 * dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_in = x * self.mask
        st = self.net(x_in)
        s, t = st.chunk(2, dim=-1)
        s = torch.tanh(s) * _REALNVP_MAX_S * (1.0 - self.mask)
        t = t * (1.0 - self.mask)
        z = self.mask * x + (1.0 - self.mask) * (x * torch.exp(s) + t)
        log_det = (s * (1.0 - self.mask)).sum(dim=-1)
        return z, log_det


class RealNVPFirewall(nn.Module):
    """Стек coupling-слоёв + базовое N(0, I) на z."""

    def __init__(self, dim: int, n_couplings: int, hidden_dim: int):
        super().__init__()
        self.dim = dim
        masks: list[torch.Tensor] = []
        for k in range(n_couplings):
            m = torch.zeros(dim)
            start = k % 2
            m[start::2] = 1.0
            masks.append(m)
        self.couplings = nn.ModuleList(
            AffineCoupling(dim, masks[i], hidden_dim) for i in range(n_couplings)
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        log_det = x.new_zeros(x.shape[0])
        z = x
        for c in self.couplings:
            z, ld = c(z)
            log_det = log_det + ld
        return z, log_det

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        z, log_det = self.forward(x)
        d = float(self.dim)
        log_pz = -0.5 * (z**2).sum(dim=-1) - 0.5 * d * math.log(2.0 * math.pi)
        return log_pz + log_det


def build_realnvp(dim: int, *, n_couplings: int = 10, hidden_dim: int = 160) -> RealNVPFirewall:
    return RealNVPFirewall(dim, n_couplings=n_couplings, hidden_dim=hidden_dim)


def standardize_rows(
    x: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    *,
    z_clip: float | None = 5.0,
) -> torch.Tensor:
    """Стандартизация; по умолчанию клип |z| для численной устойчивости coupling exp(s)."""
    z = (x - mean) / std
    if z_clip is not None:
        c = float(z_clip)
        z = torch.clamp(z, -c, c)
    return z


@torch.no_grad()
def log_prob_numpy(
    model: RealNVPFirewall,
    mean: torch.Tensor,
    std: torch.Tensor,
    x_np,
    *,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """log p(x) для numpy-батча (каждая строка — вектор признаков)."""
    model.eval()
    x = torch.as_tensor(x_np, dtype=torch.float32, device=device)
    mean_d = mean.to(device=device, dtype=x.dtype)
    std_d = std.to(device=device, dtype=x.dtype)
    xn = standardize_rows(x, mean_d, std_d)
    return model.log_prob(xn).detach().cpu().numpy()
