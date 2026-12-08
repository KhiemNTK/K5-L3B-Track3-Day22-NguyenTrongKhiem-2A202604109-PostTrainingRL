"""S4: length-normalized importance sampling and clipping for one sequence."""

from statistics import geometric_mean

from rlvr.objectives import _is_finite_number, clipped_token_loss


def sequence_loss(token_ratios: list[float], advantage: float, eps_low: float = 0.2,
                  eps_high: float | None = None) -> float:
    """Apply one clipped loss to the geometric mean ratio over unmasked tokens."""
    if (not isinstance(token_ratios, list) or not token_ratios
            or any(not _is_finite_number(ratio) or ratio < 0 for ratio in token_ratios)):
        raise ValueError("Expected at least one finite, nonnegative token ratio")
    ratio = 0.0 if 0 in token_ratios else geometric_mean(token_ratios)
    return clipped_token_loss(ratio, advantage, eps_low, eps_high)
