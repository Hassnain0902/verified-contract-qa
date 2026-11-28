"""Metrics with no heavy dependencies: char-level retrieval P/R, verifier P/R/F1,
calibration (ECE), AUROC, bootstrap intervals, and risk-coverage."""
import numpy as np


# ---- retrieval (LegalBench-RAG style, character level) -------------------
def merge_intervals(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def _length(iv):
    return sum(e - s for s, e in iv)


def _intersection(a, b):
    i = j = total = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        total += max(0, hi - lo)
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def char_precision_recall(retrieved, gold):
    """Precision = overlapping chars / retrieved chars; recall = overlapping chars / gold chars."""
    r, g = merge_intervals(retrieved), merge_intervals(gold)
    inter = _intersection(r, g)
    return (inter / _length(r) if r else 0.0), (inter / _length(g) if g else 0.0)


def snippet_hit_recall(retrieved, gold):
    """Fraction of gold snippets touched by at least one retrieved chunk."""
    if not gold:
        return 0.0
    return sum(any(min(e, ge) > max(s, gs) for s, e in retrieved) for gs, ge in gold) / len(gold)


# ---- verifier (positive class = UNSUPPORTED, the minority) ----------------
def prf_unsupported(y_supported, p_supported, threshold=0.5):
    y = np.asarray(y_supported) == 0
    pred = np.asarray(p_supported) < threshold
    tp = int((pred & y).sum()); fp = int((pred & ~y).sum()); fn = int((~pred & y).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


def ece(y_supported, p_supported, bins=10):
    y, p = np.asarray(y_supported, float), np.asarray(p_supported, float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def auroc(y_true, score):
    """AUROC via the rank-sum formula (ties get average rank)."""
    y, s = np.asarray(y_true).astype(bool), np.asarray(score, float)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = s.argsort()
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def bootstrap_ci(fn, *arrays, n=1000, seed=0, alpha=0.05):
    """95% percentile interval of fn(*resampled_arrays)."""
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(a) for a in arrays]
    m = len(arrays[0])
    if m == 0:
        return float("nan"), float("nan")
    vals = []
    for _ in range(n):
        idx = rng.integers(0, m, m)
        vals.append(fn(*[a[idx] for a in arrays]))
    return float(np.nanpercentile(vals, 100 * alpha / 2)), float(np.nanpercentile(vals, 100 * (1 - alpha / 2)))


def risk_coverage(conf, error):
    """Answer the most confident first. Returns (coverage, risk) arrays and AURC."""
    conf, error = np.asarray(conf, float), np.asarray(error, float)
    order = np.argsort(-conf, kind="stable")
    cum_err = np.cumsum(error[order])
    k = np.arange(1, len(conf) + 1)
    coverage, risk = k / len(conf), cum_err / k
    return coverage, risk, float(risk.mean()) if len(risk) else float("nan")
