from __future__ import annotations


def cumulative_prune_targets(total_ratio: float, rounds: int) -> list[float]:
    """End-of-round cumulative fraction of original channels to remove (linear schedule)."""
    if rounds < 1:
        raise ValueError("pruning.rounds must be >= 1")
    if not 0.0 <= total_ratio <= 1.0:
        raise ValueError("pruning.ratio must be between 0 and 1")
    return [((i + 1) / float(rounds)) * total_ratio for i in range(rounds)]


def round_prune_ratio(total_ratio: float, rounds: int, round_idx: int, prev_cumulative: float) -> float:
    """
    Torch-Pruning ``pruning_ratio`` for one outer round.

    Each round removes another slice of the *original* channel count; TP applies
  ratio relative to *current* width, so we convert with delta / remaining.
    """
    target = cumulative_prune_targets(total_ratio, rounds)[round_idx]
    delta = target - prev_cumulative
    remaining = 1.0 - prev_cumulative
    if delta <= 0.0:
        return 0.0
    if remaining <= 0.0:
        raise ValueError("cannot prune further: model already at or beyond target sparsity")
    return delta / remaining
