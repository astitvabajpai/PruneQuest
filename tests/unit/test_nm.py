"""CPU-only integration tests. No hub access, pretrained checkpoints or GPU required."""

import json

import pytest
import torch
from torch import nn

from prunequest.benchmarks.base import EvaluationResult
from prunequest.benchmarks.constraints import ConstraintSuite, MetricSpec
from prunequest.pruning import PrunerRegistry, benchmark_nm, validate_nm_checkpoint
from prunequest.pruning import nm_benchmark
from prunequest.reporting.perf_benchmark import PerfBenchmarkConfig


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(100, 8)
        self.first = nn.Linear(8, 8)
        self.second = nn.Linear(8, 8)
        self.head = nn.Linear(8, 100, bias=False)
        self.first_seen = []

    def forward(self, input_ids, attention_mask=None):
        self.first_seen.append(input_ids.tolist())
        return self.head(self.second(self.first(input=self.embedding(input_ids)).relu()))

    def generate(self, input_ids, attention_mask, **kwargs):
        scores = self(input_ids, attention_mask)
        return torch.cat([input_ids, scores[:, -1].argmax(-1, keepdim=True)], dim=1)


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(43)
        return TinyLM()


def calibration():
    yield {"input_ids": torch.tensor([[1, 2, 3, 0]]), "attention_mask": torch.tensor([[1, 1, 1, 0]])}
    yield {"input_ids": torch.tensor([[4, 2, 5]])}


def scores(accuracy):
    return {"validation": EvaluationResult(total=100, correct=round(100 * accuracy), accuracy=accuracy)}


@pytest.mark.parametrize("engine", ["wanda", "sparsegpt"])
@pytest.mark.parametrize("pattern", ["2:4", "4:8"])
def test_streaming_prune_save_reload(model, engine, pattern, tmp_path):
    original_params = [id(p) for p in model.parameters()]
    before = sum(p.numel() for p in model.parameters())
    embedding = model.embedding.weight.detach().clone()
    bias = model.first.bias.detach().clone()
    pruner = PrunerRegistry.get_nm_pruner(engine, pattern=pattern)
    report = pruner.prune(model, ["first", "second"], calibration)
    assert report.accepted == ["first", "second"]
    assert [t.calibration_rows for t in report.trials] == [6, 6]
    assert [id(p) for p in model.parameters()] == original_params
    assert sum(p.numel() for p in model.parameters()) == before
    assert torch.equal(embedding, model.embedding.weight)
    assert torch.equal(bias, model.first.bias)
    assert len(model.first_seen) == 4
    manifest = tmp_path / "sparsity.json"
    report.save_manifest(manifest)
    metadata = json.loads(manifest.read_text())
    assert metadata["storage"] == "dense_masked" and metadata["params_removed"] == 0
    assert bool(metadata["candidate_packer"]) == (pattern == "2:4")
    torch.save(model.state_dict(), tmp_path / "model.pt")
    restored = TinyLM()
    restored.load_state_dict(torch.load(tmp_path / "model.pt", weights_only=True))
    assert validate_nm_checkpoint(restored, manifest) == ["first", "second"]
    inputs = next(calibration())
    torch.testing.assert_close(model(**inputs), restored(**inputs))
    with torch.no_grad():
        # Alter only the mask in one group while preserving density.
        group = restored.first.weight[0, : report.config.m]
        left = (group == 0).nonzero()[0].item()
        right = (group != 0).nonzero()[0].item()
        group[left], group[right] = group[right].clone(), 0.0
    with pytest.raises(ValueError, match="first: checkpoint mask mismatch"):
        validate_nm_checkpoint(restored, manifest)


def test_reference_baseline_is_fixed_and_rejection_restores_only_current_layer(model):
    model.train()
    model.first.eval()
    saved = model.second.weight.detach().clone()
    values = iter([1.0, 0.96, 0.93])

    def evaluate(current):
        assert not current.training
        assert not current.first._forward_pre_hooks
        assert not current.second._forward_pre_hooks
        return scores(next(values))

    suite = ConstraintSuite({"validation": MetricSpec(retention=0.95)})
    report = PrunerRegistry.get_nm_pruner().prune(
        model, ["first", "second"], calibration, constraints=suite, evaluate=evaluate
    )
    assert report.accepted == ["first"]
    assert model.first.weight.count_nonzero() == 32
    assert torch.equal(model.second.weight, saved)
    assert not report.trials[-1].constraints["validation"]["passed"]
    assert model.training and not model.first.training and model.second.training


def test_secondary_metric_rejects_candidate(model):
    suite = ConstraintSuite({"validation": MetricSpec(retention=0.9)})
    suite.add_guardrail("validation", MetricSpec(name="ece", higher_is_better=False, max_threshold=0.1))
    measurements = iter([0.05, 0.2])

    def evaluate(current):
        data = scores(0.97)
        data["validation"].metrics["ece"] = next(measurements)
        return data

    initial = model.first.weight.detach().clone()
    report = PrunerRegistry.get_nm_pruner().prune(model, ["first"], calibration, constraints=suite, evaluate=evaluate)
    assert not report.accepted
    assert torch.equal(initial, model.first.weight)


@pytest.mark.parametrize("stage", ["batches", "evaluate"])
def test_transient_hooks_and_weights_restored_on_error(model, stage):
    original = model.first.weight.detach().clone()

    def batches():
        yield from calibration()
        if stage == "batches":
            raise RuntimeError("calibration failed")

    def evaluate(current):
        if not torch.equal(original, current.first.weight):
            raise RuntimeError("evaluation failed")
        return scores(1.0)

    with pytest.raises(RuntimeError, match="failed"):
        PrunerRegistry.get_nm_pruner().prune(
            model,
            ["first"],
            batches,
            constraints=ConstraintSuite({"validation": MetricSpec()}),
            evaluate=evaluate,
        )
    assert torch.equal(model.first.weight, original)
    assert not model.first._forward_pre_hooks and model.training


def test_batch_cap_does_not_consume_extra_data(model):
    def batches():
        yield next(calibration())
        raise AssertionError("batch limit was exceeded")

    report = PrunerRegistry.get_nm_pruner(max_batches=1).prune(model, ["first"], batches)
    assert report.trials[0].calibration_rows == 3


@pytest.mark.parametrize("case", ["tied", "alias", "shape", "duplicate", "nonlinear", "meta"])
def test_invalid_later_target_fails_before_mutation(model, case):
    names = ["first", "head"]
    if case == "tied":
        model.head.weight = model.embedding.weight
    elif case == "alias":
        model.head.weight = nn.Parameter(model.embedding.weight.detach())
    elif case == "shape":
        model.head = nn.Linear(7, 100)
    elif case == "duplicate":
        names[1] = "first"
    elif case == "nonlinear":
        names[1] = "embedding"
    elif case == "meta":
        model.head = nn.Linear(8, 100, device="meta")
    original = model.first.weight.detach().clone()
    with pytest.raises((ValueError, TypeError)):
        PrunerRegistry.get_nm_pruner().prune(model, names, calibration)
    assert torch.equal(original, model.first.weight)
    assert not model.first_seen


def test_require_replayable_batches_and_real_constraints(model):
    pruner = PrunerRegistry.get_nm_pruner()
    with pytest.raises(TypeError, match="factory"):
        pruner.prune(model, ["first"], calibration())
    with pytest.raises(ValueError, match="both"):
        pruner.prune(model, ["first"], calibration, evaluate=lambda _: scores(0.9))
    with pytest.raises(ValueError, match="empty"):
        pruner.prune(model, ["first"], calibration, constraints=ConstraintSuite(), evaluate=lambda _: scores(0.9))


@pytest.mark.parametrize("pattern,reason", [("2:4", "CUDA"), ("4:8", "4:8")])
def test_cpu_benchmark_does_not_invent_sparse_speedup(model, pattern, reason):
    report = PrunerRegistry.get_nm_pruner(pattern=pattern).prune(model, ["first"], calibration)
    state = torch.random.get_rng_state()
    result = benchmark_nm(model, None, report, PerfBenchmarkConfig(warmup_runs=0, repeat_runs=1))
    assert torch.equal(state, torch.random.get_rng_state())
    assert model.training
    assert result["execution"] == "dense_masked"
    assert result["packed"] is None and result["decode_speedup_x"] is None
    assert result["prefill_speedup_x"] is None
    assert result["dense_masked"]["decode_tokens_per_sec"] > 0
    assert reason in result["fallback_reason"]


def test_partial_packing_failure_restores_original_parameters_and_hooks(model, monkeypatch):
    report = PrunerRegistry.get_nm_pruner().prune(model, ["first", "second"], calibration)
    original = model.first.weight
    calls = []

    def pack(weight):
        calls.append(weight)
        if len(calls) == 2:
            assert model.first.weight is not original
            raise RuntimeError("unsupported backend")
        return weight.clone()

    monkeypatch.setattr(nm_benchmark, "_packing_limit", lambda *args: None)
    monkeypatch.setattr(torch.sparse, "to_sparse_semi_structured", pack, raising=False)
    result = benchmark_nm(model, None, report, PerfBenchmarkConfig(warmup_runs=0, repeat_runs=1))
    assert "unsupported backend" in result["fallback_reason"]
    assert result["packed"] is None
    assert model.first.weight is original and not model.first._forward_hooks
    assert model.training


def test_packed_measurement_replays_prompts_and_restores_model(model, monkeypatch):
    # Stand in for the CUDA packer only. Both runs still exercise the real
    # benchmarker, including prefill, generate, timing and model restoration.
    report = PrunerRegistry.get_nm_pruner().prune(model, ["first"], calibration)
    original = model.first.weight
    model.first_seen.clear()
    monkeypatch.setattr(nm_benchmark, "_packing_limit", lambda *args: None)
    monkeypatch.setattr(torch.sparse, "to_sparse_semi_structured", lambda w: w.clone(), raising=False)
    result = benchmark_nm(model, None, report, PerfBenchmarkConfig(warmup_runs=0, repeat_runs=1))
    assert result["fallback_reason"] is None and result["packed"] is not None
    assert model.first_seen[:2] == model.first_seen[-2:]
    assert model.first.weight is original and not model.first._forward_hooks


def test_changed_mask_refuses_benchmark(model):
    report = PrunerRegistry.get_nm_pruner().prune(model, ["first"], calibration)
    with torch.no_grad():
        model.first.weight[0, :4].copy_(model.first.weight[0, :4].roll(1))
    with pytest.raises(ValueError, match="mask changed"):
        benchmark_nm(model, None, report, PerfBenchmarkConfig())


def test_qwen2_projection_roundtrip_without_weights_from_the_hub(tmp_path):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    names = ["model.layers.0.self_attn.q_proj", "model.layers.0.mlp.down_proj"]
    report = PrunerRegistry.get_nm_pruner("sparsegpt", block_size=16).prune(model, names, calibration)
    model.save_pretrained(tmp_path)
    manifest = tmp_path / "nm.json"
    report.save_manifest(manifest)
    reloaded = Qwen2ForCausalLM.from_pretrained(tmp_path, local_files_only=True).eval()
    assert validate_nm_checkpoint(reloaded, manifest) == names
    with torch.no_grad():
        inputs = next(calibration())
        torch.testing.assert_close(reloaded(**inputs).logits, model(**inputs).logits)
