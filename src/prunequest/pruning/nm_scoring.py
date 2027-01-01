"""Streaming activation statistics and per-row N:M weight selection."""

import math
from dataclasses import dataclass
from typing import Literal

import torch


@dataclass(frozen=True)
class NMConfig:
    """N denotes the number of live weights per M consecutive input channels."""

    engine: Literal["wanda", "sparsegpt"] = "wanda"
    pattern: Literal["2:4", "4:8"] = "2:4"
    block_size: int = 128
    damp: float = 0.01
    max_batches: int = 32
    chunk_rows: int = 1024

    def __post_init__(self):
        if self.engine not in ("wanda", "sparsegpt"):
            raise ValueError("engine must be wanda or sparsegpt")
        if self.pattern not in ("2:4", "4:8"):
            raise ValueError("pattern must be 2:4 or 4:8")
        for field in ("block_size", "max_batches", "chunk_rows"):
            value = getattr(self, field)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field} must be a positive integer")
        if self.block_size % self.m:
            raise ValueError("block_size must be divisible by the group width")
        if not math.isfinite(self.damp) or self.damp <= 0:
            raise ValueError("damp must be finite and positive")

    @property
    def m(self) -> int:
        return int(self.pattern[-1])

    @property
    def n(self) -> int:
        return self.m // 2


def _keep(scores: torch.Tensor, available: torch.Tensor, n: int) -> torch.Tensor:
    """Stable ranking breaks equal scores in input-column order."""
    ranked = scores.masked_fill(~available, -torch.inf).argsort(dim=-1, descending=True, stable=True)
    return torch.zeros_like(available).scatter_(-1, ranked[..., :n], True)


def validate_nm_weight(weight: torch.Tensor, config: NMConfig) -> None:
    """Validate actual stored values, including any rounding to the target dtype."""
    if weight.ndim != 2 or weight.numel() == 0 or weight.shape[1] % config.m:
        raise ValueError(f"expected a nonempty matrix with input width divisible by {config.m}")
    if not torch.isfinite(weight).all():
        raise ValueError("non-finite weight")
    counts = torch.count_nonzero(weight.reshape(-1, config.m), dim=-1)
    if not torch.all(counts == config.n):
        raise ValueError(f"weight does not satisfy exact {config.pattern} sparsity")


class ActivationStats:
    """One layer's sufficient statistics. No forwards, batches or activations are retained."""

    def __init__(self, width: int, device: torch.device, config: NMConfig):
        if width <= 0 or width % config.m:
            raise ValueError(f"input width must be a positive multiple of {config.m}")
        self.config = config
        self.width = width
        self.rows = 0
        self.blocks = []
        for start in range(0, width, config.block_size):
            size = min(config.block_size, width - start)
            shape = (size,) if config.engine == "wanda" else (size, size)
            self.blocks.append(torch.zeros(shape, dtype=torch.float32, device=device))

    @torch.no_grad()
    def update(self, inputs: torch.Tensor, attention_mask: torch.Tensor | None = None) -> None:
        if inputs.ndim < 2 or inputs.shape[-1] != self.width:
            raise ValueError("calibration input width does not match layer")
        flat = inputs.reshape(-1, self.width)
        valid = None
        if attention_mask is not None:
            if attention_mask.ndim != 2 or attention_mask.numel() != flat.shape[0]:
                raise ValueError("attention_mask must align with the layer's token rows")
            if inputs.ndim == 3 and attention_mask.shape != inputs.shape[:2]:
                raise ValueError("attention_mask shape does not match the input batch")
            valid = attention_mask.reshape(-1).to(device=flat.device, dtype=torch.bool)
        for offset in range(0, flat.shape[0], self.config.chunk_rows):
            rows = flat[offset : offset + self.config.chunk_rows]
            if valid is not None:
                rows = rows[valid[offset : offset + self.config.chunk_rows]]
            if not rows.numel():
                continue
            rows = rows.to(device=self.blocks[0].device, dtype=torch.float32)
            for acc, x in zip(self.blocks, rows.split(self.config.block_size, dim=1)):
                if self.config.engine == "wanda":
                    acc.add_(x.square().sum(dim=0))
                else:
                    acc.addmm_(x.T, x)
            self.rows += rows.shape[0]

    @torch.no_grad()
    def prune(self, weight: torch.Tensor) -> torch.Tensor:
        """Compute a candidate without changing the live model."""
        if not self.rows:
            raise ValueError("no calibration rows reached this layer")
        if weight.ndim != 2 or weight.shape[1] != self.width or not weight.is_floating_point():
            raise ValueError("expected a floating-point weight matrix matching activation width")
        if not torch.isfinite(weight).all() or not all(torch.isfinite(b).all() for b in self.blocks):
            raise ValueError("non-finite weights or calibration statistics")
        config = self.config
        result = torch.empty_like(weight)
        for i, stats in enumerate(self.blocks):
            start = i * config.block_size
            end = start + stats.shape[0]
            w = weight[:, start:end].float()
            available = w.ne(0)
            if (available.reshape(-1, config.m).sum(dim=1) < config.n).any():
                raise ValueError("too few nonzero weights in a group to preserve existing zeros")
            if config.engine == "wanda":
                scores = (w.abs() * stats.sqrt()).reshape(-1, config.m)
                keep = _keep(scores, available.reshape_as(scores), config.n).reshape_as(w)
                result[:, start:end] = weight[:, start:end].masked_fill(~keep, 0)
            else:
                result[:, start:end] = self._compensate(w, stats, available)
        validate_nm_weight(result, config)
        return result

    def _compensate(self, weights, gram, available):
        # SparseGPT within a block-diagonal approximation of X^T X. A block as
        # wide as the layer uses the full covariance. Damping also covers dead channels.
        h = gram / self.rows
        scale = h.diagonal().mean().clamp_min(torch.finfo(h.dtype).eps)
        h.diagonal().add_(self.config.damp * scale)
        inverse = torch.cholesky_inverse(torch.linalg.cholesky(h))
        upper = torch.linalg.cholesky(inverse, upper=True)
        w = weights.clone()
        for start in range(0, w.shape[1], self.config.m):
            stop = start + self.config.m
            scores = (w[:, start:stop] / upper.diagonal()[start:stop]).square()
            keep = _keep(scores, available[:, start:stop], self.config.n)
            for col in range(start, stop):
                current = w[:, col]
                selected = current.masked_fill(~keep[:, col - start], 0)
                error = (current - selected) / upper[col, col]
                # Apply the loss-minimizing correction to as-yet unprocessed columns.
                w[:, col + 1 :].addr_(error, upper[col, col + 1 :], alpha=-1)
                w[:, col] = selected
        return w
