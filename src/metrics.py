"""Calibration and split-conformal utilities (NumPy / PyTorch).

References
- Guo et al., 2017. On Calibration of Modern Neural Networks (ECE, temperature scaling).
- Sadinle et al., 2019 (LAC score); Romano et al., 2020 (APS score).
- Angelopoulos & Bates, 2021. A Gentle Introduction to Conformal Prediction.
"""
import numpy as np
import torch
import torch.nn.functional as F


def ece(probs, y, n_bins=15):
    conf = probs.max(1)
    pred = probs.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return total


def reliability_bins(probs, y, n_bins=15):
    conf = probs.max(1)
    acc = (probs.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out.append({"lo": float(lo), "hi": float(hi), "n": int(m.sum()),
                        "confidence": float(conf[m].mean()), "accuracy": float(acc[m].mean())})
    return out


def fit_temperature(logits, y, iters=200):
    """Fit a single temperature T > 0 by minimising NLL on held-out data."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=iters)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())


def conformal_quantile(scores, alpha):
    """k-th smallest score with k = ceil((n + 1)(1 - alpha)). If k > n (too few
    calibration points for this alpha), the valid threshold is +inf: every
    label is kept."""
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return np.inf
    return float(np.sort(scores)[k - 1])


def conformal_threshold_lac(cal_probs, cal_y, alpha):
    scores = 1 - cal_probs[np.arange(len(cal_y)), cal_y]
    return conformal_quantile(scores, alpha)


def sets_lac(probs, qhat):
    return probs >= 1 - qhat


def _aps_scores(probs, labels, u):
    order = np.argsort(-probs, axis=1)
    sorted_p = np.take_along_axis(probs, order, 1)
    cums = np.cumsum(sorted_p, 1)
    rank = np.argsort(order, axis=1)[np.arange(len(labels)), labels]
    p_y = probs[np.arange(len(labels)), labels]
    return cums[np.arange(len(labels)), rank] - u * p_y


def conformal_threshold_aps(cal_probs, cal_y, alpha, rng):
    u = rng.uniform(size=len(cal_y))
    scores = _aps_scores(cal_probs, cal_y, u)
    return conformal_quantile(scores, alpha)


def sets_aps(probs, qhat, rng):
    n, k = probs.shape
    u = rng.uniform(size=n)
    order = np.argsort(-probs, axis=1)
    sorted_p = np.take_along_axis(probs, order, 1)
    cums = np.cumsum(sorted_p, 1)
    # randomized APS: class at rank j is included if cums_j - u * p_j <= qhat
    include_sorted = (cums - u[:, None] * sorted_p) <= qhat
    sets = np.zeros((n, k), dtype=bool)
    np.put_along_axis(sets, order, include_sorted, 1)
    return sets


def set_stats(sets, y, n_classes):
    covered = sets[np.arange(len(y)), y]
    sizes = sets.sum(1)
    per_class = {}
    for c in range(n_classes):
        m = y == c
        if m.any():
            per_class[str(c)] = {"n": int(m.sum()), "coverage": float(covered[m].mean()),
                                 "mean_set_size": float(sizes[m].mean())}
    return {"coverage": float(covered.mean()), "mean_set_size": float(sizes.mean()),
            "singleton_rate": float((sizes == 1).mean()), "empty_rate": float((sizes == 0).mean()),
            "size_histogram": {str(s): int((sizes == s).sum()) for s in range(n_classes + 1)},
            "per_class": per_class}
