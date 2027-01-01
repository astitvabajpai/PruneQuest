# Structural Pruning

PruneQuest contains multiple pruning paths. Check the selected implementation and model adapter for exact supported operations; shared terminology does not imply identical behavior across workflows.

## Layer pruning

The core pruning package includes importance scoring and layer-removal components (`src/prunequest/pruning/`). Model-specific surgery belongs to adapters in `src/prunequest/models/`. Correct surgery must update the module structure and any configuration or layer indices required by the model implementation.

## FLAP width pruning

The separate FLAP package implements calibration, scoring, channel slicing, evaluation, and checkpoint workflows. See `src/prunequest/flap/` and sample configurations in `configs/`. Only attempt projection layouts explicitly handled by the relevant adapter.

## Joint sweep

Joint sweep orchestration lives in `src/prunequest/sweep/` and `src/prunequest/orchestrator/`. Read the corresponding configuration schema and CLI help before changing or launching a sweep.

## Calibrated N:M weight sparsity (Python API)

This opt-in path keeps exactly 2 live weights per 4 input channels or 4 per 8
in each row of selected linear layers. The checkpoint still uses dense tensors.
Parameter counts, layer shapes and the structural search budget stay unchanged.
Use the standalone API with a loaded model and explicit target names. The
layer-removal controller expects layer indices and cannot run these trials.

```python
from prunequest.benchmarks.constraints import ConstraintSuite, MetricSpec
from prunequest.pruning import PrunerRegistry, validate_nm_checkpoint

# calibration_loader must be re-iterable, deterministic and on the model device.
# evaluate_validation(model) returns {"dev": EvaluationResult(...)} on a fixed split.
pruner = PrunerRegistry.get_nm_pruner(
    "sparsegpt", pattern="2:4", block_size=128, max_batches=16
)
report = pruner.prune(
    model,
    ["model.layers.0.self_attn.q_proj", "model.layers.0.mlp.down_proj"],
    calibration_batches=lambda: iter(calibration_loader),
    constraints=ConstraintSuite({"dev": MetricSpec(retention=0.99)}),
    evaluate=evaluate_validation,
)
for trial in report.trials:
    print(trial.name, trial.accepted, trial.constraints)

model.save_pretrained("candidate")
report.save_manifest("candidate/nm.json")
restored = type(model).from_pretrained("candidate", local_files_only=True)
validate_nm_checkpoint(restored, "candidate/nm.json")
```

Use separate calibration and validation splits. Keep final test data out of
both. Each batch is a mapping of model keyword arguments. A binary 2-D
`attention_mask` must align with the token rows seen by the targeted layer.
The pruner replays batches once per target in order. Calibration sees earlier
accepted changes. Each trial compares with the same original validation scores.
Rejection or an evaluator exception restores the current layer. Previously
accepted layers stay committed. Omit both `constraints` and `evaluate` for
unconditional trials. A shared embedding or tied projection, a quantized
wrapper or a width incompatible with the pattern requires another target.

- [Wanda](https://arxiv.org/abs/2306.11695) ranks each weight by its absolute
  magnitude times the L2 norm of its input channel.
- [SparseGPT](https://arxiv.org/abs/2301.00774) uses a damped block-diagonal
  Gram matrix. It chooses a mask per group and compensates subsequent columns
  within the block. For input width K and block width B, calibration statistics
  use O(K B) space instead of O(K²). Set B to K for a full covariance matrix.
  This increases factorization cost. B must be divisible by the group width.
- Both engines work on one layer at a time, keep a single CPU rollback copy
  during evaluation and preserve existing zeros. A group with too few live
  values or a candidate that loses a retained value to rounding raises an
  error before applying that candidate. Further training can change the mask.
  The sidecar checks the actual zero positions on reload.

### Measuring packed inference

```python
from prunequest.pruning import benchmark_nm
from prunequest.reporting.perf_benchmark import PerfBenchmarkConfig

if report.accepted:
    parameter = next(model.parameters())
    settings = PerfBenchmarkConfig(device=str(parameter.device), dtype=str(parameter.dtype))
    print(benchmark_nm(model, tokenizer, report, settings))
```

Use a single-device causal LM with `generate`. This compares the same masked
weights in dense and temporarily packed form, replaying the same prompts.
The packing path tries PyTorch semi-structured kernels only for 2:4 on
CUDA compute capability 8.0 or later with contiguous fp16/bf16 copies and
dimensions divisible by 64. Original parameters stay live for restoration,
so packing needs additional memory. The test for 4:8 stays dense because
four live weights in eight columns do not imply two in each half.
Inspect `execution`, `fallback_reason` and `packed`. Speedup is unset on
fallback. A successful packing benchmark measures this particular device
and workload, with no guarantee of lower latency.

## Correctness principles

- Physical module/tensor surgery is required for structural parameter reduction; masking is a different method.
- Validate model forward behavior after surgery and ensure saved configurations match the resulting structure.
- Compare candidates to a stable unpruned baseline using the same evaluation setup.
- Rejected candidates must not contaminate accepted state. Preserve rollback and checkpoint lifecycle guarantees when modifying search code.
- Avoid concurrent copies of large models on constrained devices; follow existing cleanup and device-transfer patterns.

The formulas and implementation details are algorithm-specific. Use code and tests as the authoritative reference when documenting a particular scoring method.

## Activation-weighted SVD

For dense Qwen2, Llama and Mistral causal LMs, JIPO can run one terminal
SVD candidate on the baseline or on the last accepted structural checkpoint.
Use a fresh output directory for each budget. Omit both options to leave the
existing search unchanged.

```bash
prunequest full-sweep --config configs/full_sweep.yaml --svd-ratio 0.25 --svd-only --output runs/svd
prunequest full-sweep --config configs/full_sweep.yaml --svd-ratio 0.25 --output runs/mixed
```

The equivalent YAML keys are `pruning.svd_ratio` (fraction strictly between
0 and 1) and `pruning.svd_only` (default false). The Python helper defaults to
standalone mode.

```python
from prunequest.api import run_svd
from prunequest.sweep.config import JointSweepConfig

cfg = JointSweepConfig.from_yaml("configs/full_sweep.yaml")
cfg.output_dir = "runs/svd-api"
summary = run_svd(cfg, ratio=0.25, standalone=True)
```

The budget covers attention Q/K/V/O and MLP gate/up/down weight matrices.
For an m by n weight, rank is floor((1 − ratio) mn / (m + n)). Rounding
can increase savings. A rank below one is rejected. Embeddings, output
head, biases and norms are excluded. Whole-model savings are reported
from actual parameter counts.

Calibration uses unpadded questions and collects XᵀX for one decoder block
at a time. With LLᵀ equal to that second moment plus diagonal damping,
the truncated SVD of WL minimizes the regularized output residual.
A triangular solve recovers the input factor. Each block requires another
calibration pass, and the original modules stay resident during the trial.
Allow extra memory for both factors, float32 statistics and SVD workspace.

JIPO screens loss, checks benchmark retention, then validates the export in
a fresh process. The live model returns to the dense parent even on success.
Resuming an accepted SVD run returns the completed summary. To reload the
saved factors with Transformers, review the exported `modeling_svd.py` first.
Only allow code execution for a trusted checkpoint.

```python
from transformers import AutoModelForCausalLM

path = summary["best_checkpoint"]["checkpoint_path"]
if summary["best_checkpoint"]["action_type"] == "svd":
    model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True)
```

Offline CPU tests cover tiny random models, including uniform MLP slicing
and block removal before SVD. Quantized weights, MoE, nonuniform widths
and distributed execution are outside this path. Parameter reduction
alone does not guarantee lower latency or retained accuracy.
