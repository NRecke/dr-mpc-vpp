"""Quantile forecasts -> stage-wise empirical distributions (paper Sec. 3)."""
import numpy as np
import pandas as pd


def triangular_weights(q_levels, min_w=0.02, alpha=1.0):
    """
    q_levels: e.g. [0.1,0.2,...,0.9]
    min_w   : lifts tails so q10/q90 keep some mass
    alpha   : >1 sharper peak, <1 flatter
    """
    q_levels = np.asarray(q_levels, dtype=float)
    dist = np.abs(q_levels - 0.5) / 0.4          # map 0.1/0.9 -> 1, 0.5 -> 0
    w = np.clip(1.0 - dist, 0.0, 1.0) ** alpha   # triangular shape
    w = w + min_w
    w = w / w.sum()
    return w


def _extract_qcols(df):
    cols = sorted([c for c in df.columns if c.startswith("q")],
                  key=lambda x: int(x[1:]))
    q_levels = np.array([int(c[1:]) / 100.0 for c in cols], dtype=float)
    return cols, q_levels


def _largest_remainder_counts(weights, n_total):
    """
    Convert fractional weights to integers summing exactly to n_total (Hamilton method).
    """
    raw = weights * n_total
    base = np.floor(raw).astype(int)
    short = n_total - base.sum()
    # distribute remaining by largest fractional part
    frac_idx = np.argsort(-(raw - base))
    base[frac_idx[:short]] += 1
    return base


def quantiles_to_stagewise_empirical(df_quant: pd.DataFrame,
                                     n_per_t: int = 200,
                                     min_w: float = 0.02,
                                     alpha: float = 1.0,
                                     weights = 'triangular'):
    """
    For each timestamp t:
      - build symmetric weights over q10..q90
      - replicate quantile values according to those weights
      - return a dict time -> samples_t (length n_per_t), representing the
        empirical stage-wise distribution (uniform over replicated samples)
    Also returns the compact (values, probs) per t if you want the pmf directly.
    """
    cols, q_levels = _extract_qcols(df_quant)
    values_mat = df_quant[cols].to_numpy()  # (T,Q)
    times = df_quant.index

    if weights == 'triangular':
        base_weights = triangular_weights(q_levels, min_w=min_w, alpha=alpha)  # (Q,)
    else:
        raise ValueError(f"Only triangular weights are used in the paper, got {weights!r}")

    empirical = {}          # time -> np.array shape (n_per_t,)
    pmf_values = {}         # time -> support values (Q,)
    pmf_probs = {}          # time -> probs over those values (Q,)

    for t_idx, ts in enumerate(times):
        v = values_mat[t_idx]                  # (Q,)
        counts = _largest_remainder_counts(base_weights, n_per_t)
        samples_t = np.repeat(v, counts)       # (n_per_t,)
        empirical[ts] = samples_t
        pmf_values[ts] = v
        pmf_probs[ts] = base_weights

    return empirical, pmf_values, pmf_probs
