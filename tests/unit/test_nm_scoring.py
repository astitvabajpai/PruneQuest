"""Small independent numeric references for the two N:M scorers."""

import pytest
import torch

from prunequest.pruning.nm_scoring import ActivationStats, NMConfig, validate_nm_weight


@pytest.mark.parametrize("engine", ["wanda", "sparsegpt"])
@pytest.mark.parametrize("pattern", ["2:4", "4:8"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_exact_counts_and_preexisting_zeros_in_partial_last_block(engine, pattern, dtype):
    config = NMConfig(engine, pattern, block_size=16, chunk_rows=3)
    gen = torch.Generator().manual_seed(19)
    x = torch.randn(2, 7, 24, generator=gen)
    w = torch.randn(5, 24, generator=gen).to(dtype)
    w[:, ::4] = 0
    original = w.clone()
    stats = ActivationStats(24, w.device, config)
    stats.update(x[0])
    stats.update(x[1])
    candidate = stats.prune(w)
    assert torch.equal(w, original)
    assert torch.equal(candidate, stats.prune(w))
    assert candidate.dtype == dtype
    assert (candidate[w == 0] == 0).all()
    assert torch.all(candidate.reshape(-1, config.m).count_nonzero(dim=1) == config.n)
    assert stats.rows == 14
    assert len(stats.blocks) == 2
    assert sum(b.numel() for b in stats.blocks) == (24 if engine == "wanda" else 16**2 + 8**2)


def test_wanda_uses_column_norms_not_weight_magnitude_and_excludes_padding():
    stats = ActivationStats(4, torch.device("cpu"), NMConfig(chunk_rows=1))
    stats.update(torch.tensor([[[0.0, 1.0, 3.0, 2.0], [1000.0, 0.0, 0.0, 0.0]]]), torch.tensor([[1, 0]]))
    stats.update(torch.tensor([[0.0, 1.0, 4.0, 3.0]]))
    assert stats.rows == 2
    assert torch.equal(stats.blocks[0], torch.tensor([0.0, 2.0, 25.0, 13.0]))
    assert stats.prune(torch.tensor([[100.0, -4.0, 2.0, -2.0]])).tolist() == [[0.0, 0.0, 2.0, -2.0]]


@pytest.mark.parametrize("engine", ["wanda", "sparsegpt"])
def test_ties_dead_channels_and_existing_zero(engine):
    stats = ActivationStats(4, torch.device("cpu"), NMConfig(engine))
    stats.update(torch.zeros(2, 4))
    assert stats.prune(torch.tensor([[0.0, 1.0, 1.0, 1.0]])).tolist() == [[0.0, 1.0, 1.0, 0.0]]


def test_sparsegpt_matches_sequential_constrained_least_squares():
    # A small correlated input. Solve each remaining least-squares problem
    # directly, independently of the triangular update used by the implementation.
    x = torch.tensor([[2.0, 1.0, 2.0, 0.0], [0.0, 2.0, 0.0, 1.0], [1.0, 1.0, 1.0, 2.0], [3.0, 1.0, 0.0, 1.0]])
    original = torch.tensor([[0.05, -0.08, 3.0, -2.0]])
    h = x.T @ x
    h += torch.eye(4) * (0.01 * h.diag().mean())
    expected = original[0].clone()
    for i in range(2):
        expected[i + 1 :] += torch.linalg.solve(h[i + 1 :, i + 1 :], h[i + 1 :, i] * expected[i])
        expected[i] = 0
    stats = ActivationStats(4, x.device, NMConfig("sparsegpt"))
    stats.update(x)
    pruned = stats.prune(original)[0]
    torch.testing.assert_close(pruned, expected)
    masked = original[0].clone()
    masked[:2] = 0
    assert torch.norm(x @ (pruned - original[0])) < torch.norm(x @ (masked - original[0]))


@pytest.mark.parametrize("engine", ["wanda", "sparsegpt"])
def test_streamed_statistics_agree_with_one_shot(engine):
    gen = torch.Generator().manual_seed(1)
    inputs = torch.randn(3, 9, 16, generator=gen)
    mask = torch.arange(9).expand(3, -1) < 7
    weight = torch.randn(4, 16, generator=gen)
    one = ActivationStats(16, weight.device, NMConfig(engine))
    one.update(inputs[mask])
    streamed = ActivationStats(16, weight.device, NMConfig(engine, chunk_rows=2))
    for batch, valid in zip(inputs, mask):
        streamed.update(batch, valid.unsqueeze(0))
    torch.testing.assert_close(streamed.prune(weight), one.prune(weight))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"engine": "unknown"},
        {"pattern": "1:3"},
        {"block_size": 10},
        {"block_size": 0},
        {"chunk_rows": False},
        {"max_batches": -1},
        {"damp": float("nan")},
        {"damp": 0},
    ],
)
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        NMConfig(**kwargs)


def test_malformed_or_untouched_stats_do_not_make_masks():
    stats = ActivationStats(4, torch.device("cpu"), NMConfig())
    with pytest.raises(ValueError, match="no calibration"):
        stats.prune(torch.ones(1, 4))
    with pytest.raises(ValueError, match="width"):
        stats.update(torch.ones(3, 5))
    with pytest.raises(ValueError, match="attention_mask"):
        stats.update(torch.ones(2, 3, 4), torch.ones(3, 2))
    stats.update(torch.ones(2, 4))
    with pytest.raises(ValueError, match="too few"):
        stats.prune(torch.tensor([[0.0, 0.0, 0.0, 1.0]]))
    with pytest.raises(ValueError, match="non-finite"):
        stats.prune(torch.tensor([[1.0, 2.0, 3.0, float("inf")]]))
    stats.update(torch.full((2, 4), float("nan")))
    with pytest.raises(ValueError, match="non-finite"):
        stats.prune(torch.ones(1, 4))


@pytest.mark.parametrize(
    "weight",
    [
        torch.empty(0, 4),
        torch.ones(2, 5),
        torch.ones(4),
        torch.zeros(2, 4),
        torch.tensor([[0.0, 0.0, 1.0, float("nan")]]),
    ],
)
def test_validate_stored_values(weight):
    with pytest.raises(ValueError):
        validate_nm_weight(weight, NMConfig())
