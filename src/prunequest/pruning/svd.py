"""Activation-weighted low-rank compression for dense decoder projections."""

from collections import defaultdict
from contextlib import contextmanager
from math import floor

import torch
from torch import nn

from prunequest.pruning.base import BasePruner, PruningCandidate, PruningResult
from prunequest.pruning.modeling_svd import FactorizedLinear

PROJECTIONS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


@torch.no_grad()
def factorize(source, gram, rank, damping=1e-5):
    """Minimize the squared output residual under the damped second moment."""
    if not 0 <= damping < 1:
        raise ValueError("damping must be in [0, 1)")
    if not torch.isfinite(gram).all() or gram.diagonal().mean() <= 0:
        raise ValueError("Need finite, nonzero calibration activations")
    gram = gram.clone()
    gram.diagonal().add_(damping * gram.diagonal().mean())
    lower = torch.linalg.cholesky(gram)
    weight = source.weight.to(device=gram.device, dtype=gram.dtype)
    u, s, vh = torch.linalg.svd(weight @ lower, full_matrices=False)
    # Solve B L = V_r^T without explicitly inverting the whitening factor.
    right = torch.linalg.solve_triangular(lower, vh[:rank], upper=False, left=False)
    result = FactorizedLinear(source, rank)
    result.reduce.weight.copy_(right)
    result.expand.weight.copy_(u[:, :rank] * s[:rank])
    result.requires_grad_(source.weight.requires_grad)
    if source.bias is not None:
        result.expand.bias.copy_(source.bias)
        result.expand.bias.requires_grad_(source.bias.requires_grad)
    if not all(torch.isfinite(p).all() for p in result.parameters()):
        raise ValueError("Factorization overflowed the target dtype")
    return result


def rank_plan(model, ratio):
    """Uniform fractional savings per eligible weight matrix, rounded down in rank."""
    if not 0 < ratio < 1:
        raise ValueError("SVD reduction ratio must be between zero and one")
    if model.config.model_type not in {"qwen2", "llama", "mistral"} or hasattr(model.config, "prunequest_svd"):
        raise ValueError("Expected an unfactorized dense Qwen2, Llama or Mistral")
    plan = {}
    for path, layer in model.named_modules():
        if not path.startswith("model.layers.") or path.split(".")[-1] not in PROJECTIONS:
            continue
        if type(layer) is not nn.Linear or not layer.weight.is_floating_point():
            raise ValueError(f"Expected an unquantized dense layer at {path}")
        m, n = layer.weight.shape
        rank = floor((1 - ratio) * m * n / (m + n))
        if rank < 1:
            raise ValueError(f"Requested reduction leaves no rank for {path}")
        plan[path] = rank
    if not plan:
        raise ValueError("No eligible dense projections")
    return plan


@torch.no_grad()
def collect(model, paths, batches):
    """Keep only one block's activation statistics. Each batch is an unpadded sample."""
    grams = {}
    handles = []

    def observe(layer, args):
        x = args[0].detach().reshape(-1, layer.in_features).float()
        if layer not in grams:
            grams[layer] = x.T @ x
        else:
            grams[layer].addmm_(x.T, x)

    try:
        for path in paths:
            handles.append(model.get_submodule(path).register_forward_pre_hook(observe))
        for batch in batches:
            if "attention_mask" in batch and not batch["attention_mask"].all():
                raise ValueError("Use unpadded calibration examples")
            model(**batch, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return grams


class SVDPruner(BasePruner):
    """Hold the original projections until the candidate is committed or rolled back."""

    def __init__(self, batches=()):
        self.batches = batches
        self.originals = {}

    def supports(self, adapter):
        return adapter.model.config.model_type in {"qwen2", "llama", "mistral"}

    def analyze(self, adapter, **kwargs):
        return rank_plan(adapter.model, kwargs["ratio"])

    def propose_candidates(self, adapter, analysis_results, top_k=3):
        if top_k < 1:
            return []
        savings = 0
        for path, rank in analysis_results.items():
            m, n = adapter.model.get_submodule(path).weight.shape
            savings += m * n - rank * (m + n)
        return [PruningCandidate("svd", "svd", {"ranks": analysis_results}, savings)]

    def rollback(self, model):
        if self.originals:
            for path, layer in self.originals.items():
                parent, name = path.rsplit(".", 1)
                setattr(model.get_submodule(parent), name, layer)
            self.originals.clear()
            if hasattr(model.config, "prunequest_svd"):
                del model.config.prunequest_svd

    def apply_pruning(self, adapter, candidate):
        model = adapter.model
        if self.originals or hasattr(model.config, "prunequest_svd"):
            raise ValueError("SVD is a terminal compression step")
        batches = list(self.batches)
        if not batches:
            raise ValueError("Provide calibration batches")
        plan = candidate.target_info["ranks"]
        blocks = defaultdict(list)
        for path in plan:
            blocks[path.split(".")[2]].append(path)
        before = sum(p.numel() for p in model.parameters())
        modes = {module: module.training for module in model.modules()}
        model.eval()
        try:
            for paths in blocks.values():
                grams = collect(model, paths, batches)
                for path in paths:
                    parent, name = path.rsplit(".", 1)
                    source = model.get_submodule(path)
                    replacement = factorize(source, grams.pop(source), plan[path])
                    replacement.train(modes[source])
                    self.originals[path] = source
                    setattr(model.get_submodule(parent), name, replacement)
            after = sum(p.numel() for p in model.parameters())
            if before - after != candidate.estimated_param_reduction or after >= before:
                raise ValueError("Unexpected SVD parameter count")
            model.config.prunequest_svd = dict(plan)
            return PruningResult(candidate, before, after, before - after, after / before, True)
        except BaseException:
            self.rollback(model)
            raise
        finally:
            for module, training in modes.items():
                module.training = training


@contextmanager
def svd_trial(model, batches, ratio):
    """Evaluate or export the candidate, then restore the exact parent modules."""
    from types import SimpleNamespace
    from prunequest.pruning.registry import PrunerRegistry

    pruner = PrunerRegistry.get_pruner("svd", batches=batches)
    adapter = SimpleNamespace(model=model)
    plan = pruner.analyze(adapter, ratio=ratio)
    (candidate,) = pruner.propose_candidates(adapter, plan)
    result = pruner.apply_pruning(adapter, candidate)
    try:
        yield result
    finally:
        pruner.rollback(model)
