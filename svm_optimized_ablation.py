# -*- coding: utf-8 -*-
"""SVM with noisy data: controlled 2x2 ablation of LOSS x KNN WEIGHTING.

Topic: Improving the SVM loss for classifying noisy data.

Main comparison uses the SAME C, split, scaler, and corrupted examples:
    Hinge SVM       = Hinge loss          + no sample weights
    Huber SVM       = Huberized hinge     + no sample weights
    Weighted Hinge  = Hinge loss          + normalized KNN weights
    RWH-SVM         = Huberized hinge     + normalized KNN weights

The primary result is an ABLATION, not an assertion that Huberization alone
is responsible for all gains. A second, OPTIONAL experiment uses clean-label
cross validation to tune C for each model (`--tune`), then tests on untouched
held-out examples. CV preprocessing and KNN weights are fitted in each fold.

Install: python -m pip install numpy scipy scikit-learn matplotlib
Run:     python svm_optimized_ablation.py
Fast:    python svm_optimized_ablation.py --quick
More:    python svm_optimized_ablation.py --seeds 20 --tune
Other:   python svm_optimized_ablation.py --dataset synthetic --quick

Outputs are saved in ./report_output_ablation next to this script.
"""

import argparse
import csv
import os
import time
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

# Windows process-detection workaround, before importing scikit-learn.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.stats import t as student_t
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ========== CONFIGURATION ==========
TEST_SIZE = 0.20
C_FIXED = 1.0
C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
DELTA = 0.5
K_NEIGHBORS = 7
EPSILON = 0.1
GAMMA = 2.0
MAX_ITER = 3000

MODEL_SPECS = {
    "Hinge SVM": ("hinge", False),
    "Huber SVM": ("huber", False),
    "Weighted Hinge": ("hinge", True),
    "RWH-SVM": ("huber", True),
}
MODEL_NAMES = list(MODEL_SPECS)
COLORS = {
    "Hinge SVM": "#666666",
    "Huber SVM": "#e18732",
    "Weighted Hinge": "#239b87",
    "RWH-SVM": "#3169c5",
}
METRICS = ("Accuracy", "BalancedAcc", "MalignantF1", "MalignantRecall", "AUC")
PRIMARY_METRIC = "Accuracy"


@dataclass(frozen=True)
class NoiseConfig:
    label_noise: float = 0.10
    outlier_rate: float = 0.10
    feature_noise: float = 0.50
    outlier_scale: float = 4.0
    outlier_flips_label: bool = False  # True: recreate stronger, legacy-type outliers


def hinge_loss(z, delta=None):
    return np.maximum(0.0, 1.0 - np.asarray(z, dtype=float))


def hinge_grad(z, delta=None):
    # A valid subgradient; hinge is NOT differentiable at z=1.
    return np.where(np.asarray(z) < 1.0, -1.0, 0.0)


def huber_loss(z, delta=DELTA):
    """Huberized hinge: smooths z in (1-delta, 1), not all outlier margins."""
    if delta <= 0:
        raise ValueError("delta must be > 0")
    z = np.asarray(z, dtype=float)
    return np.where(z >= 1, 0.0,
                    np.where(z > 1 - delta, ((1 - z) ** 2) / (2 * delta),
                             1 - z - delta / 2))


def huber_grad(z, delta=DELTA):
    if delta <= 0:
        raise ValueError("delta must be > 0")
    z = np.asarray(z, dtype=float)
    return np.where(z >= 1, 0.0,
                    np.where(z > 1 - delta, (z - 1) / delta, -1.0))


def load_dataset(dataset):
    if dataset == "breast_cancer":
        d = load_breast_cancer()
        return d.data.astype(float), np.where(d.target == 1, 1.0, -1.0)
    if dataset == "synthetic":
        X, yy = make_classification(
            n_samples=800, n_features=20, n_informative=12, n_redundant=6,
            n_clusters_per_class=2, class_sep=1.2, flip_y=0,
            random_state=2026,
        )
        return X.astype(float), np.where(yy == 1, 1.0, -1.0)
    raise ValueError(f"Unsupported dataset: {dataset}")


def split_raw(X, y, seed):
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=seed)


def corrupt_data(X_raw, y, noise, seed):
    """Corrupt TRAIN ONLY, with seeded independent noise components.

    Noise magnitudes are defined in units of the clean TRAIN feature std;
    this is a simulation-only way of specifying a comparable noise scale.
    The model's scaler is fitted on the CORRUPTED training matrix afterwards.
    The test set and CV validation examples are never corrupted.
    """
    n = len(y)
    mean = X_raw.mean(axis=0)
    std = X_raw.std(axis=0)
    std = np.where(std > 1e-12, std, 1.0)
    Xz = (X_raw - mean) / std
    y_out = y.copy()

    r_feat = np.random.default_rng(np.random.SeedSequence([seed, 11]))
    r_out = np.random.default_rng(np.random.SeedSequence([seed, 22]))
    r_label = np.random.default_rng(np.random.SeedSequence([seed, 33]))
    if noise.feature_noise:
        Xz = Xz + noise.feature_noise * r_feat.normal(size=Xz.shape)

    n_out = min(n, int(round(noise.outlier_rate * n)))
    out_idx = r_out.permutation(n)[:n_out]
    out_mask = np.zeros(n, dtype=bool)
    out_mask[out_idx] = True
    if n_out:
        scale = r_out.uniform(0.75, 1.25, (n_out, 1)) * noise.outlier_scale
        Xz[out_idx] = Xz[out_idx] * scale + r_out.normal(0, 0.5, (n_out, Xz.shape[1]))
        if noise.outlier_flips_label:
            y_out[out_idx] *= -1

    n_flip = min(n, int(round(noise.label_noise * n)))
    flip_idx = r_label.permutation(n)[:n_flip]
    flip_mask = np.zeros(n, dtype=bool)
    flip_mask[flip_idx] = True
    y_out[flip_idx] *= -1
    true_flip_mask = y_out != y  # Actual changed labels, including any double flips.

    return Xz * std + mean, y_out, {
        "outlier": out_mask,
        "label_flip": flip_mask,
        "actually_wrong_label": true_flip_mask,
    }


def preprocess(X_train_raw, X_eval_raw, y_train_clean, noise, corrupt_seed):
    """Fit scaler ONLY on the contaminated training partition, not validation/test."""
    X_bad_raw, y_bad, masks = corrupt_data(X_train_raw, y_train_clean, noise, corrupt_seed)
    scaler = StandardScaler().fit(X_bad_raw)
    return (
        scaler.transform(X_bad_raw), scaler.transform(X_eval_raw),
        scaler.transform(X_train_raw), y_bad, masks,
    )


def knn_weights(X, y, k=K_NEIGHBORS, eps=EPSILON, gamma=GAMMA):
    """KNN local label agreement; normalize weights to MEAN=1 for fair C.

    Raw confidence a_i=eps+(1-eps)*q_i**gamma, q_i in [0,1].
    Relative weights then a_i / mean(a). Without this normalization,
    weighted SVM also silently reduces the effective penalty C.
    """
    n = len(y)
    if n < 2:
        raise ValueError("KNN needs at least 2 training samples")
    k = max(1, min(int(k), n - 1))
    neighbor_ids = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(
        X, return_distance=False,
    )
    q = np.empty(n, dtype=float)
    for i, ids in enumerate(neighbor_ids):
        nn = ids[ids != i][:k]
        q[i] = np.mean(y[nn] == y[i])
    raw = eps + (1.0 - eps) * q ** gamma
    weights = raw / raw.mean()
    return weights, q, raw


def fit_model(X, y, C, model_name, weights=None):
    """Minimize 0.5*||w||^2 + C/n * sum_i a_i L(y_i*(w*x_i+b)).

    Hinge: exact convex SVC linear solver, with C_sklearn = C/n.
    Huberized hinge: smooth convex objective solved using L-BFGS-B.
    Solvers differ, so timing comparisons are informative only, NOT causal.
    """
    loss, use_knn = MODEL_SPECS[model_name]
    n, d = X.shape
    a = np.ones(n) if not use_knn else np.asarray(weights, dtype=float)
    if a.shape != (n,):
        raise ValueError("Missing or invalid sample weights")
    if C <= 0:
        raise ValueError("C must be positive")

    start = time.perf_counter()
    if loss == "hinge":
        svc = SVC(kernel="linear", C=C / n, tol=1e-7)
        svc.fit(X, y, sample_weight=a)
        w, b = svc.coef_.ravel(), float(svc.intercept_[0])
        status = bool(svc.fit_status_ == 0)
        message = "SVC: converged" if status else "SVC: solver warning"
        iterations = int(np.max(np.asarray(svc.n_iter_)))
    else:
        def objective(theta):
            w, b = theta[:d], theta[d]
            margin = y * (X @ w + b)
            weighted = a * huber_loss(margin, DELTA)
            value = 0.5 * (w @ w) + (C / n) * weighted.sum()
            coeffs = (C / n) * a * huber_grad(margin, DELTA) * y
            gradient = np.concatenate([w + X.T @ coeffs, [coeffs.sum()]])
            return value, gradient

        res = minimize(
            objective, np.zeros(d + 1), method="L-BFGS-B", jac=True,
            options={"maxiter": MAX_ITER, "ftol": 1e-11, "gtol": 1e-7,
                     "maxls": 50},
        )
        w, b = res.x[:d], float(res.x[d])
        status = bool(res.success)
        message = str(res.message)
        iterations = int(res.nit)
        if not status:
            warnings.warn(f"{model_name}: optimizer did not converge: {message}")

    elapsed = time.perf_counter() - start
    return {"w": w, "b": b, "converged": status,
            "message": message, "iterations": iterations, "fit_time": elapsed}


def predict(model, X):
    score = X @ model["w"] + model["b"]
    return np.where(score >= 0, 1.0, -1.0), score


def evaluate(model, X, y):
    pred, score = predict(model, X)
    metrics = {
        "Accuracy": accuracy_score(y, pred),
        "BalancedAcc": balanced_accuracy_score(y, pred),
        "MalignantPrecision": precision_score(y, pred, pos_label=-1, zero_division=0),
        "MalignantRecall": recall_score(y, pred, pos_label=-1, zero_division=0),
        "MalignantF1": f1_score(y, pred, pos_label=-1, zero_division=0),
        # Positive class for ROC here is -1, so reverse the decision score.
        "AUC": roc_auc_score((y == -1).astype(int), -score),
    }
    return metrics, pred


def run_trial(X, y, seed, noise, cs=None):
    """One paired trial: all four models get IDENTICAL train/test and noise."""
    Xtr, Xte, ytr, yte = split_raw(X, y, seed)
    Xn, Xtest, Xclean, yn, masks = preprocess(Xtr, Xte, ytr, noise, seed + 10000)

    knn_start = time.perf_counter()
    weights, agreement, raw_weights = knn_weights(Xn, yn)
    knn_time = time.perf_counter() - knn_start

    result = {
        "seed": seed, "noise": noise, "models": {},
        "data": (Xclean, Xtest, ytr, yte, Xn, yn, masks),
        "weights": weights, "raw_weights": raw_weights,
        "knn_agreement": agreement,
        "actual_flip_rate": masks["actually_wrong_label"].mean(),
    }
    for name in MODEL_NAMES:
        _, use_knn = MODEL_SPECS[name]
        c = C_FIXED if cs is None else cs[name]
        model = fit_model(Xn, yn, c, name, weights if use_knn else None)
        metrics, pred = evaluate(model, Xtest, yte)
        model.update({
            "C": c, "m": metrics, "pred": pred,
            "weight_time": knn_time if use_knn else 0.0,
            "total_time": model["fit_time"] + (knn_time if use_knn else 0.0),
        })
        result["models"][name] = model
    return result


def tune_c_on_clean_validation(X, y, seed, noise, cv_folds=5):
    """Optional *oracle clean-validation* study on synthetically corrupted data.

    No test access; CV validation examples are left clean. This assumes that
    clean labels are available for validation (not always realistic). For each
    fold, corrupt only the CV training partition and fit its OWN scaler/KNN.
    """
    Xtr, _, ytr, _ = split_raw(X, y, seed)
    splitter = StratifiedKFold(cv_folds, shuffle=True, random_state=seed + 20000)
    folds = []
    for i, (it, iv) in enumerate(splitter.split(Xtr, ytr)):
        Xt, Xv, _, yt, _ = preprocess(
            Xtr[it], Xtr[iv], ytr[it], noise, corrupt_seed=seed + 30000 + i,
        )
        wt, _, _ = knn_weights(Xt, yt)
        folds.append((Xt, Xv, yt, ytr[iv], wt))

    chosen = {}
    for name in MODEL_NAMES:
        _, use_weights = MODEL_SPECS[name]
        candidates = []
        for C in C_GRID:
            scores = []
            for Xt, Xv, yt, yv, wt in folds:
                model = fit_model(Xt, yt, C, name, wt if use_weights else None)
                p, _ = predict(model, Xv)
                scores.append(balanced_accuracy_score(yv, p))
            candidates.append(float(np.mean(scores)))
        chosen[name] = C_GRID[int(np.argmax(candidates))]
    return chosen


def mean_ci(values):
    """Descriptive 95% t interval over paired random seeds (NOT independent cohorts)."""
    a = np.asarray(values, float)
    mean = float(a.mean())
    if len(a) < 2:
        return mean, 0.0, 0.0
    sd = float(a.std(ddof=1))
    half = float(student_t.ppf(0.975, df=len(a) - 1) * sd / np.sqrt(len(a)))
    return mean, sd, half


def ablation_effects(trials, metric=PRIMARY_METRIC):
    def diff(trial, a, b):
        return trial["models"][a]["m"][metric] - trial["models"][b]["m"][metric]

    contrasts = [
        ("Loss alone: Huber - Hinge", "Huber SVM", "Hinge SVM"),
        ("KNN alone: Weighted Hinge - Hinge", "Weighted Hinge", "Hinge SVM"),
        ("Loss with KNN: RWH - Weighted Hinge", "RWH-SVM", "Weighted Hinge"),
        ("KNN with Huber: RWH - Huber", "RWH-SVM", "Huber SVM"),
        ("Combined: RWH - Hinge", "RWH-SVM", "Hinge SVM"),
    ]
    outputs = []
    for label, a, b in contrasts:
        ds = np.array([diff(t, a, b) for t in trials]) * 100
        mean, sd, half = mean_ci(ds)
        outputs.append({"contrast": label, "mean_pp": mean,
                        "sd_pp": sd, "ci95_half_pp": half,
                        "wins": int((ds > 0).sum()), "n": len(ds)})

    interaction = np.array([
        diff(t, "RWH-SVM", "Weighted Hinge") - diff(t, "Huber SVM", "Hinge SVM")
        for t in trials
    ]) * 100
    mean, sd, half = mean_ci(interaction)
    outputs.append({"contrast": "Interaction (difference-in-differences)",
                    "mean_pp": mean, "sd_pp": sd, "ci95_half_pp": half,
                    "wins": int((interaction > 0).sum()), "n": len(interaction)})
    return outputs


def csv_write(path, fieldnames, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_trials_csv(trials, path, experiment):
    rows = []
    for trial in trials:
        noise = trial["noise"]
        for name, m in trial["models"].items():
            rows.append({
                "experiment": experiment, "seed": trial["seed"], "model": name,
                "label_noise": noise.label_noise, "outlier_rate": noise.outlier_rate,
                "feature_noise": noise.feature_noise,
                "outlier_flips_label": int(noise.outlier_flips_label),
                "actual_flip_rate": trial["actual_flip_rate"],
                "C": m["C"], "delta": DELTA,
                "k": K_NEIGHBORS, "gamma": GAMMA, "epsilon": EPSILON,
                "converged": int(m["converged"]), "iterations": m["iterations"],
                "fit_time": m["fit_time"], "weight_time": m["weight_time"],
                "total_time": m["total_time"],
                **m["m"],
            })
    fields = [
        "experiment", "seed", "model", "label_noise", "outlier_rate",
        "feature_noise", "outlier_flips_label", "actual_flip_rate",
        "C", "delta", "k", "gamma", "epsilon", "converged",
        "iterations", "fit_time", "weight_time", "total_time",
        "Accuracy", "BalancedAcc", "MalignantPrecision", "MalignantRecall",
        "MalignantF1", "AUC",
    ]
    csv_write(path, fields, rows)


def savefig(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name, dpi=160)
    plt.close(fig)


def fig_loss_functions(out):
    z = np.linspace(-3, 2, 600)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, fun, grad, color in (
        ("Hinge", hinge_loss, hinge_grad, COLORS["Hinge SVM"]),
        ("Huberized hinge", huber_loss, huber_grad, COLORS["RWH-SVM"]),
    ):
        axs[0].plot(z, fun(z), label=name, lw=2, color=color)
        axs[1].plot(z, grad(z), label=name, lw=2, color=color)
    axs[0].set_title("Loss L(z)")
    axs[1].set_title("Derivative / subgradient dL/dz")
    for ax in axs:
        ax.axvline(1, ls="--", alpha=.5, color="black")
        ax.axvline(1 - DELTA, ls=":", alpha=.5, color="black")
        ax.set_xlabel("Margin z = y * (w.x + b)")
        ax.legend()
        ax.grid(alpha=.25)
    fig.suptitle(f"Hinge vs Huberized hinge (delta={DELTA}). Far-outlier slopes stay at -1")
    savefig(fig, out, "fig7_loss_functions.png")


def fig_data_overview(trial, out):
    Xclean, _, yclean, _, Xbad, ybad, masks = trial["data"]
    pca = PCA(n_components=2, random_state=42).fit(Xclean)
    clean, bad = pca.transform(Xclean), pca.transform(Xbad)
    good = ~masks["outlier"] & ~masks["label_flip"]
    low = np.percentile(clean, 1, axis=0)
    high = np.percentile(clean, 99, axis=0)
    span = np.maximum(high - low, 1)
    xx = (low[0] - span[0] * .45, high[0] + span[0] * .45)
    yy = (low[1] - span[1] * .45, high[1] + span[1] * .45)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(clean[:, 0], clean[:, 1], c=np.where(yclean > 0, "tab:blue", "tab:orange"),
                    s=15, alpha=.6)
    axes[0].set_title("Clean training features (PCA 2D)")
    axes[1].scatter(bad[good, 0], bad[good, 1],
                    c=np.where(ybad[good] > 0, "tab:blue", "tab:orange"),
                    s=15, alpha=.5, label="Other samples")
    a = masks["label_flip"]
    b = masks["outlier"]
    axes[1].scatter(bad[a, 0], bad[a, 1], s=70, marker="s", facecolors="none",
                    edgecolors="crimson", label=f"Label flip ({a.sum()})")
    axes[1].scatter(bad[b, 0], bad[b, 1], s=80, marker="x", c="purple",
                    label=f"Outlier ({b.sum()})")
    axes[1].set_title("Corrupted training data (same PCA projection)")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.set_xlim(xx); ax.set_ylim(yy)
        ax.grid(alpha=.25)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    savefig(fig, out, "fig1_data_overview.png")
    return pca, (xx, yy)


def fig_boundary_2d(trial, pca, limits, out):
    """ILLUSTRATION: independently refit 2D models, NOT the true 30D decision surface."""
    _, Xtest, _, yte, Xn, yn, masks = trial["data"]
    P = pca.transform(Xn)
    Peval = pca.transform(Xtest)
    weight, _, _ = knn_weights(P, yn)
    fig, axs = plt.subplots(2, 2, figsize=(12, 10), sharex=True, sharey=True)
    xx, yy = limits
    gx, gy = np.meshgrid(np.linspace(*xx, 200), np.linspace(*yy, 200))
    mesh = np.column_stack((gx.ravel(), gy.ravel()))
    for ax, name in zip(axs.ravel(), MODEL_NAMES):
        _, use_weight = MODEL_SPECS[name]
        model = fit_model(P, yn, C_FIXED, name, weight if use_weight else None)
        grid_decision = (mesh @ model["w"] + model["b"]).reshape(gx.shape)
        ax.contourf(gx, gy, grid_decision, levels=[-1e3, 0, 1e3],
                    colors=["#ffe8d2", "#d9e9ff"], alpha=.45)
        ax.contour(gx, gy, grid_decision, levels=[-1, 0, 1],
                   colors=[COLORS[name]] * 3,
                   linewidths=[1, 2, 1], linestyles=["--", "-", "--"])
        ax.scatter(P[:, 0], P[:, 1], c=np.where(yn > 0, "tab:blue", "tab:orange"),
                   alpha=.55, s=20)
        a = masks["outlier"]
        ax.scatter(P[a, 0], P[a, 1], marker="x", c="crimson", s=50)
        met, _ = evaluate(model, Peval, yte)
        ax.set_title(f"{name}: 2D Acc={met['Accuracy']:.3f}")
        ax.set_xlim(xx); ax.set_ylim(yy)
        ax.grid(alpha=.15)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    fig.suptitle("2D PCA refit for VISUALIZATION only; main scores use full dimensions")
    savefig(fig, out, "fig2_decision_boundary_2d.png")


def fig_metrics(trials, out, filename="fig3_metrics_comparison.png", title="Fixed-C 2x2 ablation"):
    labels = ["Accuracy", "Balanced acc.", "F1 class -1", "Recall class -1", "ROC-AUC"]
    x = np.arange(len(METRICS))
    width = .20
    fig, ax = plt.subplots(figsize=(13, 5.3))
    for i, name in enumerate(MODEL_NAMES):
        means, sds = [], []
        for metric in METRICS:
            vals = [t["models"][name]["m"][metric] for t in trials]
            means.append(np.mean(vals))
            sds.append(np.std(vals))
        ax.bar(x + (i - 1.5) * width, means, width, yerr=sds, capsize=2,
               label=name, color=COLORS[name])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.03)
    ax.set_ylabel("Score on untouched test (mean +/- std)")
    ax.set_title(f"{title} | {len(trials)} paired random splits")
    ax.grid(axis="y", alpha=.2)
    ax.legend(ncol=2)
    savefig(fig, out, filename)


def fig_confusion(trial, out):
    yte = trial["data"][3]
    fig, axs = plt.subplots(2, 2, figsize=(10, 9))
    for ax, name in zip(axs.ravel(), MODEL_NAMES):
        cm = confusion_matrix(yte, trial["models"][name]["pred"], labels=[-1, 1])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Class -1", "Class +1"])
        ax.set_yticks([0, 1], ["Class -1", "Class +1"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(name)
    fig.suptitle(f"Confusion matrices on untouched test (seed {trial['seed']})")
    savefig(fig, out, "fig6_confusion_matrix.png")


def fig_weights(trial, out):
    masks = trial["data"][-1]
    weights = trial["weights"]
    typical = ~(masks["outlier"] | masks["label_flip"])
    fig, ax = plt.subplots(figsize=(10, 5))
    for mask, label, color in (
        (typical, "Others", "tab:green"),
        (masks["label_flip"], "Label flip (may overlap)", "tab:red"),
        (masks["outlier"], "Feature outlier (may overlap)", "tab:purple"),
    ):
        if mask.any():
            ax.hist(weights[mask], bins=20, color=color, alpha=.5,
                    label=f"{label}: n={mask.sum()}, avg={weights[mask].mean():.2f}")
    ax.set_title("Are corrupt examples given LOWER KNN confidence?")
    ax.set_xlabel("Normalized KNN weight (mean over ALL samples = 1)")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(alpha=.2)
    savefig(fig, out, "fig5_knn_weights.png")


def fig_ablation(effects, out):
    selected = effects[:5]
    ys = np.arange(len(selected))
    fig, ax = plt.subplots(figsize=(11, 5.2))
    mean = [e["mean_pp"] for e in selected]
    err = [e["ci95_half_pp"] for e in selected]
    ax.barh(ys, mean, xerr=err, capsize=4,
            color=["#e18732", "#239b87", "#3169c5", "#87a8dc", "#555555"])
    ax.set_yticks(ys, [e["contrast"] for e in selected])
    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("Paired test Accuracy gain (percentage points), 95% CI")
    ax.set_title("ABLATION: separate loss effect from KNN-weight effect")
    ax.grid(axis="x", alpha=.25)
    savefig(fig, out, "fig10_ablation_effects.png")


def run_noise_sweeps(X, y, seeds, noise_base, rates, out):
    """SINGLE-FACTOR SWEEPS: only one noise type is active in each curve."""
    groups = (
        ("outlier", "outlier_rate", "fig4_outlier_sweep.png", "Outlier fraction"),
        ("label_noise", "label_noise", "fig8_label_noise_sweep.png", "Label flip fraction"),
        ("feature_noise", "feature_noise", "fig9_feature_noise_sweep.png", "Gaussian feature-noise sigma"),
    )
    rows = []
    for scenario, param, fname, xlabel in groups:
        if scenario == "feature_noise":
            levels = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5]
        else:
            levels = rates
        # Other corruption types are ZERO; do not mistake a mixed effect for a
        # single-type effect. Outlier label flips only if explicitly requested.
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        collector = {name: {m: [] for m in ("Accuracy", "MalignantF1")}
                     for name in MODEL_NAMES}
        for level in levels:
            single = replace(noise_base, **{
                **{"label_noise": 0.0, "outlier_rate": 0.0, "feature_noise": 0.0},
                param: level,
            })
            per_model = {name: {m: [] for m in ("Accuracy", "MalignantF1")}
                         for name in MODEL_NAMES}
            for seed in range(seeds):
                trial = run_trial(X, y, seed, single)
                for name in MODEL_NAMES:
                    for metric in ("Accuracy", "MalignantF1"):
                        val = trial["models"][name]["m"][metric]
                        per_model[name][metric].append(val)
                        rows.append({
                            "scenario": scenario, "level": level, "seed": seed,
                            "model": name, "metric": metric, "value": val,
                            "C": C_FIXED,
                            "outlier_flips_label": int(single.outlier_flips_label),
                        })
            for name in MODEL_NAMES:
                for metric in ("Accuracy", "MalignantF1"):
                    vals = per_model[name][metric]
                    collector[name][metric].append((np.mean(vals), np.std(vals)))
            print(f"    {scenario}: {level:.2f} complete", flush=True)

        for ax, metric in zip(axes, ("Accuracy", "MalignantF1")):
            for name in MODEL_NAMES:
                pairs = collector[name][metric]
                means = np.array([a for a, _ in pairs])
                stds = np.array([b for _, b in pairs])
                ax.plot(levels, means, "o-", label=name, color=COLORS[name])
                ax.fill_between(levels, means - stds, means + stds,
                                color=COLORS[name], alpha=.09)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(metric)
            ax.set_ylim(0, 1.03)
            ax.grid(alpha=.2)
        axes[1].legend(fontsize=8)
        labelnote = ("; outlier also flips label" if scenario == "outlier" and
                     noise_base.outlier_flips_label else "")
        fig.suptitle(f"Isolated {scenario} sweep (C={C_FIXED}, {seeds} paired splits{labelnote})")
        savefig(fig, out, fname)
    csv_write(out / "results_sweeps.csv",
              ["scenario", "level", "seed", "model", "metric", "value",
               "C", "outlier_flips_label"], rows)


def self_test():
    # Check the smooth Huber gradient numerically away from its breakpoints.
    z = np.array([-3.0, -0.3, 0.1, 0.75, 0.9, 1.25])
    h = 1e-6
    num = (huber_loss(z + h) - huber_loss(z - h)) / (2 * h)
    assert np.allclose(num, huber_grad(z), atol=1e-6)
    assert np.all(huber_loss(np.array([1.5])) == 0)
    assert np.allclose(hinge_loss([2, 0]), [0, 1])

    X, y = load_dataset("breast_cancer")
    Xtr, Xte, ytr, _ = split_raw(X, y, 0)
    noise = NoiseConfig()
    Xn, Xt, _, yn, _ = preprocess(Xtr, Xte, ytr, noise, 12345)
    assert Xn.shape[1] == Xt.shape[1] == Xtr.shape[1]
    weights, _, _ = knn_weights(Xn, yn)
    assert np.isclose(weights.mean(), 1.0)
    for name in MODEL_NAMES:
        model = fit_model(Xn, yn, C_FIXED, name, weights)
        assert np.all(np.isfinite(model["w"])) and np.isfinite(model["b"])
        assert model["converged"], f"No convergence: {name}: {model['message']}"
    print("PASS: Huber derivative, weights normalization, four model fits")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10, help="Paired train/test splits (default 10)")
    parser.add_argument("--quick", action="store_true", help="Run a fast 3-seed, 3-level demo")
    parser.add_argument("--tune", action="store_true", help="Optional clean-validation CV experiment")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--no-sweeps", action="store_true", help="Skip three extra corruption sweeps")
    parser.add_argument("--dataset", choices=["breast_cancer", "synthetic"], default="breast_cancer")
    parser.add_argument("--outlier-flips-label", action="store_true",
                        help="Also flip labels of feature outliers (stronger legacy-style noise)")
    parser.add_argument("--out-dir", type=Path,
                        default=Path(__file__).resolve().parent / "report_output_ablation")
    parser.add_argument("--self-test", action="store_true", help="Test gradients, weights, fits")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.seeds < 1:
        parser.error("--seeds must be at least 1")
    if args.cv_folds < 2:
        parser.error("--cv-folds must be at least 2")

    n_seeds = min(args.seeds, 3) if args.quick else args.seeds
    rate_levels = [0.0, 0.15, 0.30] if args.quick else list(np.linspace(0, .30, 7))
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    noise = NoiseConfig(outlier_flips_label=args.outlier_flips_label)
    X, y = load_dataset(args.dataset)
    print("\n" + "=" * 72)
    print("SVM LOSS x KNN WEIGHTS: FAIR 2x2 ABLATION")
    print("=" * 72)
    print(f"Dataset={args.dataset}; seeds={n_seeds}; C={C_FIXED} FIXED for all 4 models")
    print(f"Train noise: flip={noise.label_noise:.0%}, outlier={noise.outlier_rate:.0%}, "
          f"Gaussian sigma={noise.feature_noise}, outliers flip labels={noise.outlier_flips_label}")
    print("Test clean; scaler fitted on corrupted TRAIN only; KNN weights mean=1.")
    print("Hinge uses linear SVC, Huber uses L-BFGS-B; fit times are not solver-controlled.")
    print("All scores computed in ORIGINAL feature space (not 2D PCA).\n", flush=True)

    trials = []
    for seed in range(n_seeds):
        t = run_trial(X, y, seed, noise)
        trials.append(t)
        bad = [n for n in MODEL_NAMES if not t["models"][n]["converged"]]
        print(f"  seed {seed + 1}/{n_seeds}: RWH Accuracy={t['models']['RWH-SVM']['m']['Accuracy']:.3f}"
              f"; actual wrong-label rate={t['actual_flip_rate']:.1%}"
              + (f"; WARN not converged: {bad}" if bad else ""), flush=True)

    print("\nMAIN RESULTS: mean +/- std on clean held-out test")
    print(f"{'Model':<18} {'Acc':>13} {'Balanced':>13} {'F1(-1)':>13} {'Recall(-1)':>13} {'AUC':>13}")
    for name in MODEL_NAMES:
        means = [f"{mean_ci([t['models'][name]['m'][k] for t in trials])[0]:.3f}"
                 f" +/- {mean_ci([t['models'][name]['m'][k] for t in trials])[1]:.3f}"
                 for k in METRICS]
        print(f"{name:<18} " + " ".join(f"{x:>13}" for x in means))

    effects = ablation_effects(trials)
    print("\nPAIRED ABLATION (Accuracy differences in percentage points)")
    for e in effects:
        print(f"  {e['contrast']}: {e['mean_pp']:+.2f} pp "
              f"(95% CI +/-{e['ci95_half_pp']:.2f}), "
              f"positive in {e['wins']}/{e['n']} paired splits")
    print("NOTE: CVs across repeated splits of ONE dataset are descriptive, not independent cohorts.")
    print("NOTE: Huberization smooths the hinge near z=1; it does not cap far-outlier loss.")
    print("NOTE: A method is NOT necessarily better just because it combines components.\n")

    save_trials_csv(trials, out / "results_trials.csv", "fixed_C_ablation")
    csv_write(out / "ablation_effects.csv",
              ["contrast", "mean_pp", "sd_pp", "ci95_half_pp", "wins", "n"], effects)
    fig_loss_functions(out)
    pca, bounds = fig_data_overview(trials[0], out)
    fig_boundary_2d(trials[0], pca, bounds, out)
    fig_metrics(trials, out)
    fig_confusion(trials[0], out)
    fig_weights(trials[0], out)
    fig_ablation(effects, out)

    if not args.no_sweeps:
        print("Noise sweeps: other noise types ZERO, same fixed C across all models.", flush=True)
        run_noise_sweeps(X, y, n_seeds, noise, rate_levels, out)

    if args.tune:
        print("\nOptional CV study: each fold rescales its training examples only.", flush=True)
        print("IMPORTANT: validation labels are CLEAN (synthetic oracle assumption).", flush=True)
        tuned_trials = []
        for seed in range(n_seeds):
            chosen = tune_c_on_clean_validation(X, y, seed, noise, cv_folds=3 if args.quick else args.cv_folds)
            trial = run_trial(X, y, seed, noise, cs=chosen)
            tuned_trials.append(trial)
            print(f"  seed {seed + 1}/{n_seeds}: selected Cs={chosen}", flush=True)
        save_trials_csv(tuned_trials, out / "results_trials_cv.csv", "clean_validation_cv")
        fig_metrics(tuned_trials, out, filename="fig11_metrics_tuned_C.png",
                    title="Tuned-C (clean-label validation) comparison")
        effects_cv = ablation_effects(tuned_trials)
        csv_write(out / "ablation_effects_cv.csv",
                  ["contrast", "mean_pp", "sd_pp", "ci95_half_pp", "wins", "n"], effects_cv)

    with open(out / "experiment_notes.txt", "w", encoding="utf-8") as f:
        f.write("FAIR LOSS x KNN ABLATION OF LINEAR SVM\n\n")
        f.write(f"Dataset: {args.dataset}. Splits/seeds: {n_seeds}. Test size: {TEST_SIZE}.\n")
        f.write(f"Base noise: {noise}.\n")
        f.write(f"Fixed C: {C_FIXED}; delta={DELTA}; KNN k={K_NEIGHBORS}; "
                f"epsilon={EPSILON}; gamma={GAMMA}.\n")
        f.write("Training scaler fitted ONLY to corrupted training data; test untouched.\n")
        f.write("Weights are mean-normalized to 1, preventing implicit C shrinkage.\n")
        f.write("Four methods differ only in loss and/or KNN weighting; hinge and Huber\n")
        f.write("use different numerical solvers (SVC vs L-BFGS-B).\n")
        f.write("In isolated sweeps the two other noise types are turned off.\n")
        f.write("The optional CV experiment assumes CLEAN validation labels exist.\n")
        f.write("Huberized hinge is established, not newly invented here.\n")
        f.write("CIs describe repeated random splits of the same dataset; do not overclaim\n")
        f.write("independent-sample statistical significance or universal superiority.\n\n")
        for e in effects:
            f.write(f"{e['contrast']}: {e['mean_pp']:+.3f} +/- {e['ci95_half_pp']:.3f} pp\n")

    print("\nDONE. Files saved to:", out.resolve(), flush=True)
    print("Core evidence: results_trials.csv, ablation_effects.csv, fig10_ablation_effects.png")
    if not args.no_sweeps:
        print("Noise evidence: fig4_outlier_sweep.png, fig8_label_noise_sweep.png,"
              " fig9_feature_noise_sweep.png")


if __name__ == "__main__":
    main()
