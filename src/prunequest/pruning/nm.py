"""Calibrated N:M sparsity for explicit linear targets, separate from layer removal."""

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path
from typing import Any

import torch
from torch import nn

from prunequest.benchmarks.base import EvaluationResult
from prunequest.benchmarks.constraints import ConstraintSuite
from prunequest.pruning.nm_scoring import ActivationStats, NMConfig, validate_nm_weight

BatchFactory = Callable[[], Iterable[Mapping[str, torch.Tensor]]]
Evaluator = Callable[[nn.Module], dict[str, EvaluationResult]]


@contextmanager
def _evaluation(model):
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            yield
    finally:
        for module, training in modes:
            module.training = training


def _resolve(model: nn.Module, names: Sequence[str]) -> dict[str, nn.Linear]:
    if not names or isinstance(names, str) or len(names) != len(set(names)):
        raise ValueError("provide a nonempty sequence of unique module names")
    # Tied output heads can alias embeddings even through distinct Parameter objects.
    owners = {}
    for key, param in model.named_parameters(remove_duplicate=False):
        if param.device.type != "meta" and param.layout == torch.strided:
            storage = (param.device, param.untyped_storage().data_ptr())
            owners.setdefault(storage, []).append(key)
    targets = {}
    for name in names:
        layer = model.get_submodule(name)
        if type(layer) is not nn.Linear:
            raise TypeError(f"{name}: expected an ordinary torch.nn.Linear")
        weight = layer.weight
        if weight.device.type == "meta" or weight.layout != torch.strided or not weight.is_floating_point():
            raise ValueError(f"{name}: expected a materialized dense floating-point weight")
        storage = (weight.device, weight.untyped_storage().data_ptr())
        if len(owners.get(storage, ())) != 1:
            raise ValueError(f"{name}: refusing to change shared or tied weights")
        targets[name] = layer
    return targets


def _mask_digest(weight):
    # Hash one chunk at a time, independent of the checkpoint's floating dtype.
    digest = hashlib.sha256()
    for block in weight.detach().split(128):
        digest.update(block.ne(0).to("cpu", torch.uint8).contiguous().numpy().tobytes())
    return digest.hexdigest()


@dataclass
class LayerTrial:
    name: str
    shape: tuple[int, int]
    calibration_rows: int
    accepted: bool
    constraints: dict[str, Any]
    mask_sha256: str | None


@dataclass
class NMReport:
    config: NMConfig
    trials: list[LayerTrial]

    @property
    def accepted(self) -> list[str]:
        return [trial.name for trial in self.trials if trial.accepted]

    def save_manifest(self, path: str | Path) -> None:
        """Write a portable sidecar next to a normal dense checkpoint."""
        packer = "torch.sparse.to_sparse_semi_structured" if self.config.pattern == "2:4" else None
        payload = {
            "format": "prunequest.nm.v1",
            "storage": "dense_masked",
            "params_removed": 0,
            "candidate_packer": packer,
            "config": asdict(self.config),
            "layers": [
                {"name": t.name, "shape": list(t.shape), "mask_sha256": t.mask_sha256}
                for t in self.trials
                if t.accepted
            ],
        }
        Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def validate_nm_checkpoint(model: nn.Module, manifest: str | Path) -> list[str]:
    """Verify exact density and zero positions after normal checkpoint reload."""
    payload = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if payload.get("format") != "prunequest.nm.v1" or payload.get("storage") != "dense_masked":
        raise ValueError("unsupported N:M manifest")
    config = NMConfig(**payload["config"])
    entries = payload["layers"]
    names = [entry["name"] for entry in entries]
    if not names:
        return []
    targets = _resolve(model, names)
    for entry in entries:
        name = entry["name"]
        weight = targets[name].weight
        if list(weight.shape) != entry["shape"]:
            raise ValueError(f"{name}: checkpoint shape mismatch")
        validate_nm_weight(weight, config)
        if _mask_digest(weight) != entry["mask_sha256"]:
            raise ValueError(f"{name}: checkpoint mask mismatch")
    return names


class NMPruner:
    """Replay calibration data per layer and compare all trials to one baseline."""

    def __init__(self, config: NMConfig):
        self.config = config

    def _collect(self, model, layer, calibration_batches):
        stats = ActivationStats(layer.in_features, layer.weight.device, self.config)
        attention_mask = None

        def observe(module, args, kwargs):
            stats.update(args[0] if args else kwargs["input"], attention_mask)

        hook = layer.register_forward_pre_hook(observe, with_kwargs=True)
        try:
            for batch in islice(calibration_batches(), self.config.max_batches):
                attention_mask = batch.get("attention_mask")
                model(**batch)
        finally:
            hook.remove()
        return stats

    def _trial(self, model, name, layer, batches, evaluate, constraints, baseline):
        stats = self._collect(model, layer, batches)
        rows = stats.rows
        candidate = stats.prune(layer.weight)
        del stats
        # Only one layer needs a rollback copy. Keep the original Parameter and
        # its optimizer references intact, including on exceptions.
        backup = layer.weight.detach().to("cpu", copy=True)
        committed = False
        try:
            layer.weight.copy_(candidate)
            del candidate
            passed, details = True, {}
            if constraints is not None:
                passed, details = constraints.check_all(evaluate(model), baseline)
            digest = _mask_digest(layer.weight) if passed else None
            trial = LayerTrial(name, tuple(layer.weight.shape), rows, passed, details, digest)
            committed = passed
            return trial
        finally:
            if not committed:
                layer.weight.copy_(backup)

    def prune(
        self,
        model: nn.Module,
        targets: Sequence[str],
        calibration_batches: BatchFactory,
        *,
        constraints: ConstraintSuite | None = None,
        evaluate: Evaluator | None = None,
    ) -> NMReport:
        """Prune in place, in target order. Earlier accepted layers remain committed.

        Supply a fresh iterable of model keyword arguments on every factory call.
        An optional evaluator must score a fixed validation split. Never use test
        data to choose the mask. Omit both arguments for unconstrained pruning.
        """
        if not callable(calibration_batches):
            raise TypeError("calibration_batches must be a replayable batch factory")
        if (evaluate is None) != (constraints is None):
            raise ValueError("provide both evaluate and constraints or neither")
        if constraints is not None and not (constraints.constraints or constraints.guardrails):
            raise ValueError("an empty ConstraintSuite cannot gate pruning")
        layers = _resolve(model, targets)
        for name, layer in layers.items():
            if not layer.in_features or not layer.out_features or layer.in_features % self.config.m:
                raise ValueError(f"{name}: incompatible linear shape for {self.config.pattern}")
        with _evaluation(model):
            baseline = evaluate(model) if evaluate else None
            trials = [
                self._trial(model, name, layer, calibration_batches, evaluate, constraints, baseline)
                for name, layer in layers.items()
            ]
        return NMReport(self.config, trials)
