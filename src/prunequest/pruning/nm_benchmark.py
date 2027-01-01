"""Measure dense masked and packed inference separately on the same workload."""

from contextlib import ExitStack
from dataclasses import asdict

import torch
from torch import nn

from prunequest.pruning.nm import NMReport, _evaluation, _mask_digest, _resolve
from prunequest.pruning.nm_scoring import validate_nm_weight
from prunequest.reporting.perf_benchmark import InferencePerfBenchmarker, PerfBenchmarkConfig


def _packing_limit(targets, pattern, device):
    if pattern != "2:4":
        return "4:8 groups do not guarantee the 2:4 layout required by PyTorch"
    if device.type != "cuda" or not torch.cuda.is_available():
        return "packing requires CUDA"
    if not hasattr(torch.sparse, "to_sparse_semi_structured"):
        return "this PyTorch version lacks semi-structured packing"
    if torch.cuda.get_device_capability(device)[0] < 8:
        return "packing requires a GPU with compute capability >= 8.0"
    for name, layer in targets.items():
        weight = layer.weight
        if weight.dtype not in (torch.float16, torch.bfloat16):
            return f"{name}: packing requires fp16 or bf16"
        # Conservative common subset across PyTorch CUDA backends.
        if any(size % 64 for size in weight.shape):
            return f"{name}: packing requires shape multiples of 64"
    return None


def benchmark_nm(
    model: nn.Module,
    tokenizer,
    report: NMReport,
    config: PerfBenchmarkConfig,
    *,
    seed: int = 0,
) -> dict:
    """Time identical masked weights with dense and (where supported) packed kernels.

    Only the comparison between the two representations measures packing gains.
    Packed parameters are temporary and are always restored before returning.
    """
    targets = _resolve(model, report.accepted)
    device = torch.device(config.device)
    if device.type == "cuda" and device.index is None and torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
    for trial in report.trials:
        if not trial.accepted:
            continue
        weight = targets[trial.name].weight
        if weight.device != device:
            raise ValueError(f"{trial.name}: benchmark device must match weight device")
        validate_nm_weight(weight, report.config)
        if _mask_digest(weight) != trial.mask_sha256:
            raise ValueError(f"{trial.name}: mask changed since pruning")

    def measure():
        # The benchmarker generates random prompts on CPU. Replay the same
        # prompts without changing the caller's random stream.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            return InferencePerfBenchmarker.measure_model(model, tokenizer, config)

    with _evaluation(model):
        dense = measure()
        result = {
            "execution": "dense_masked",
            "dense_masked": asdict(dense),
            "packed": None,
            "decode_speedup_x": None,
            "prefill_speedup_x": None,
            "fallback_reason": _packing_limit(targets, report.config.pattern, device),
        }
        if result["fallback_reason"]:
            return result
        originals = {}
        try:
            for name, layer in targets.items():
                packed = torch.sparse.to_sparse_semi_structured(layer.weight.detach().contiguous())
                originals[name] = layer.weight
                layer.weight = nn.Parameter(packed, requires_grad=False)
            # Check dispatch outside the timed region. Hooks only on the packed
            # measurement would bias a comparison on small projections.
            called = set()
            with ExitStack() as stack:
                for layer in targets.values():
                    hook = layer.register_forward_hook(lambda mod, args, out: called.add(mod))
                    stack.callback(hook.remove)
                ids = torch.zeros((1, config.prompt_length), device=device, dtype=torch.long)
                model(input_ids=ids, attention_mask=torch.ones_like(ids))
            if called != set(targets.values()):
                result["fallback_reason"] = "the benchmark did not exercise all packed layers"
                return result
            measured = measure()
            result.update(
                execution="torch_sparse_semi_structured",
                packed=asdict(measured),
                decode_speedup_x=(
                    measured.decode_tokens_per_sec / dense.decode_tokens_per_sec
                    if dense.decode_tokens_per_sec > 0
                    else None
                ),
                prefill_speedup_x=(
                    dense.prefill_latency_ms / measured.prefill_latency_ms if measured.prefill_latency_ms > 0 else None
                ),
            )
        except (RuntimeError, TypeError, ValueError) as exc:
            result["fallback_reason"] = f"{type(exc).__name__}: {exc}"
        finally:
            for name, weight in originals.items():
                targets[name].weight = weight
        return result
