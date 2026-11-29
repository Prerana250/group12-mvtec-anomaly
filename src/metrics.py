"""Evaluation code written by the team (checked against scikit-learn in scripts/06_sanity_checks.py).

auroc               Mann-Whitney U formulation, ties counted as 1/2
conformal_threshold split-conformal rule from Bates et al.: with n calibration normals and
                    level alpha, flag scores above the ceil((n+1)(1-alpha))-th smallest score
clopper_pearson     exact binomial interval for recall and FPR
paired_bootstrap    class-stratified bootstrap of a difference in AUROC between two methods
                    scored on the same images
"""
import math

import numpy as np
from scipy.stats import beta, rankdata


def auroc(labels, scores) -> float:
    labels = np.asarray(labels).astype(bool)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(scores)  # average ranks handle ties
    return float((r[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def pixel_auroc(masks, maps, max_pixels=2_000_000, seed=0) -> float:
    m = np.asarray(masks).ravel().astype(bool)
    s = np.asarray(maps, dtype=np.float32).ravel()
    if m.size > max_pixels:  # subsample uniformly; exact enough for reporting to 3 decimals
        idx = np.random.default_rng(seed).choice(m.size, max_pixels, replace=False)
        m, s = m[idx], s[idx]
    return auroc(m, s)


def conformal_threshold(calib_scores, alpha=0.05) -> float:
    s = np.sort(np.asarray(calib_scores))
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha))  # 1-based rank; 58 for n=60, alpha=0.05
    if k > n:
        return float("inf")
    return float(s[k - 1])


def clopper_pearson(k, n, conf=0.95):
    a = (1 - conf) / 2
    lo = 0.0 if k == 0 else beta.ppf(a, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a, k + 1, n - k)
    return float(lo), float(hi)


def rates_at(labels, scores, thr):
    labels = np.asarray(labels).astype(bool)
    pred = np.asarray(scores) > thr
    tp, fn = int((pred & labels).sum()), int((~pred & labels).sum())
    fp, tn = int((pred & ~labels).sum()), int((~pred & ~labels).sum())
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "recall": tp / max(1, tp + fn), "recall_ci": clopper_pearson(tp, tp + fn),
            "fpr": fp / max(1, fp + tn), "fpr_ci": clopper_pearson(fp, fp + tn)}


def bootstrap_auroc(labels, scores, n=5000, seed=0):
    """95% interval for one AUROC, resampling positives and negatives separately."""
    labels = np.asarray(labels).astype(bool)
    scores = np.asarray(scores)
    pos, neg = np.where(labels)[0], np.where(~labels)[0]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals.append(auroc(labels[idx], scores[idx]))
    return tuple(np.quantile(vals, [0.025, 0.975]).tolist())


def paired_bootstrap(labels, scores_a, scores_b, n=5000, seed=0):
    """Mean and 95% interval of AUROC(a) - AUROC(b) on the same images (class-stratified)."""
    labels = np.asarray(labels).astype(bool)
    a, b = np.asarray(scores_a), np.asarray(scores_b)
    pos, neg = np.where(labels)[0], np.where(~labels)[0]
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        d.append(auroc(labels[idx], a[idx]) - auroc(labels[idx], b[idx]))
    return float(auroc(labels, a) - auroc(labels, b)), tuple(np.quantile(d, [0.025, 0.975]).tolist())
