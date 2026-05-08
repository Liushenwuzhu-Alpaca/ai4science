"""
Enhanced main script for experiment 9.6.3.

Supports three modes:
  - analyze: single-feature analytical solving (original)
  - neural: single-feature neural network (original)
  - lasso: multi-feature LASSO regression (new, achieves R²>0.95)

Usage:
  python main_v2.py          -> lasso mode (default)
  python main_v2.py analyze  -> single-feature analytical
  python main_v2.py neural   -> single-feature neural network
"""

import pandas as pd
import numpy as np
import torch
import os
import sys
import time
from sklearn.linear_model import Lasso

from expansion_v2 import expand
from sis_ana import sis
from coefficients_fitting import fit
from result_sorting import sort_result
from result_displaying import display_result
from result_plotting import plot_result
from feature_information import FeatureInformation
from timer import Timer


def run_single_feature(data, focus, device, path, mode, sis_n=10):
    """Run single-feature SISSO pipeline (original method)."""
    ti = Timer()

    # Feature expansion
    data_expanded, space_log = expand(
        data,
        powers=[1 / 2, 2, 1 / 3, 3, -1],
        use_exp=True,
        use_log=True,
        use_binary=True,
        use_ternary=True,
    )

    # SIS filtering
    data_sis = sis(data_expanded, focus.to_numpy(), sis_n)

    # Coefficient fitting
    r2, coef, loss = fit(data_sis, focus.to_numpy(), device, mode)

    ti.stop()

    # Sort results
    results = sort_result(
        data_sis.to_numpy(), data_sis.columns.to_numpy(), r2, coef, loss, sis_n
    )

    # Write log
    display_result(results, sis_n, path, ti, mode)

    # Plot
    plot_result(results[0], focus, path, mode=mode)

    # Write space log
    _write_space_log(space_log, path, mode)

    # Print summary
    print(f"\n{'=' * 60}")
    print(f"  Mode: {mode}")
    print(f"  Total features: {data_expanded.shape[1]}")
    print(f"  SIS top-{sis_n} features selected")
    print(f"  Best R2: {results[0].get_r2():.4f}")
    print(f"  Best model: {results[0].get_full_name()}")
    print(f"  Time: {ti.cumsum()[-1]:.2f}s")
    print(f"{'=' * 60}\n")

    return results, space_log


def run_lasso(data, focus, path, sis_n=200, alpha=0.001, use_sis=True):
    """Run multi-feature LASSO regression pipeline.

    Args:
        use_sis: If True, run SIS filtering first (faster but lower R2).
                 If False, run LASSO on all expanded features (slower but higher R2).
    """
    ti = Timer()

    # Feature expansion
    data_expanded, space_log = expand(
        data,
        powers=[1 / 2, 2, 1 / 3, 3, -1],
        use_exp=True,
        use_log=True,
        use_binary=True,
        use_ternary=True,
    )

    if use_sis:
        # SIS filtering (use large n to get diverse features)
        data_sis = sis(data_expanded, focus.to_numpy(), sis_n)
        X = data_sis.to_numpy()
        feature_names = data_sis.columns.to_numpy()
    else:
        # Use ALL expanded features (no SIS filtering)
        X = data_expanded.to_numpy()
        feature_names = data_expanded.columns.to_numpy()

    # Standardize for LASSO
    y = focus.to_numpy().flatten()

    X_mean = X.mean(axis=0)
    X_std = X.std(axis=0)
    X_std[X_std < 1e-10] = 1
    X_s = (X - X_mean) / X_std
    y_mean = y.mean()
    y_std = y.std()
    y_s = (y - y_mean) / y_std

    # LASSO regression
    lasso = Lasso(alpha=alpha, max_iter=50000)
    lasso.fit(X_s, y_s)
    r2 = lasso.score(X_s, y_s)
    nonzero = np.sum(np.abs(lasso.coef_) > 1e-6)

    # Compute predictions in original scale
    y_pred_s = lasso.predict(X_s)
    y_pred = y_pred_s * y_std + y_mean
    ss_total = np.sum((y - y.mean()) ** 2)
    ss_residual = np.sum((y - y_pred) ** 2)
    r2_orig = 1 - ss_residual / ss_total
    mse_loss = float(np.mean((y - y_pred) ** 2) / 2)

    ti.stop()

    # Collect non-zero features sorted by absolute coefficient
    coef_abs = np.abs(lasso.coef_)
    ordered = np.argsort(coef_abs)[::-1]

    # Build log content
    log = ""
    log += f"mode: lasso (alpha={alpha})\n"
    log += f"time: {ti.cumsum()[-1]:.2f} s\n"
    log += f"total_features: {data_expanded.shape[1]}\n"
    if use_sis:
        log += f"sis_top_n: {sis_n}\n"
    else:
        log += f"sis_top_n: ALL (no SIS filtering)\n"
    log += f"lasso_nonzero: {nonzero}\n"
    log += f"r2_standardized: {r2:.4f}\n"
    log += f"r2_original: {r2_orig:.4f}\n"
    log += f"mse_loss: {mse_loss:.4f}\n"
    log += f"\n--- Top {min(20, nonzero)} LASSO features (sorted by |coef|) ---\n"
    log += f"{'rank':<5}{'std_coef':>12}{'feature':<60}\n"

    for i in range(min(20, nonzero)):
        idx = ordered[i]
        log += f"{i + 1:<5}{lasso.coef_[idx]:>12.4f}{feature_names[idx]:<60}\n"

    # Write log
    log_path = os.path.join(path, "log_lasso")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(log)
    print(f"LASSO log saved to {log_path}")

    # Write space log
    _write_space_log(space_log, path, "lasso")

    # Plot: y_pred vs y_real
    _plot_lasso_result(y, y_pred, r2_orig, path)

    # Print summary
    print(f"\n{'=' * 60}")
    print(f"  Mode: LASSO (alpha={alpha}, use_sis={use_sis})")
    print(f"  Total features: {data_expanded.shape[1]}")
    if use_sis:
        print(f"  SIS top-{sis_n} -> LASSO nonzero: {nonzero}")
    else:
        print(f"  All features -> LASSO nonzero: {nonzero}")
    print(f"  R2 (original scale): {r2_orig:.4f}")
    print(f"  MSE loss: {mse_loss:.4f}")
    print(f"  Time: {ti.cumsum()[-1]:.2f}s")
    print(f"{'=' * 60}\n")

    # Also run single-feature for comparison
    print("Running single-feature comparison...")
    data_sis = sis(data_expanded, focus.to_numpy(), 10)
    r2_list, coef_list, loss_list = fit(
        data_sis, focus.to_numpy(), torch.device("cpu"), "analyze"
    )
    results = sort_result(
        data_sis.to_numpy(),
        data_sis.columns.to_numpy(),
        r2_list,
        coef_list,
        loss_list,
        10,
    )

    # Append single-feature results to log
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n--- Single-feature comparison (top 10) ---\n")
        f.write(f"{'rank':<5}{'r2':>10}{'loss':>12}{'score':>10}{'model':<50}\n")
        for i, r in enumerate(results[:10]):
            f.write(
                f"{r.get_id():<5}{r.get_r2():>10.4f}{r.get_loss():>12.4f}"
                f"{r.get_score():>10.4f}{r.get_full_name():<50}\n"
            )

    return r2_orig, nonzero


def _write_space_log(space_log, path, mode):
    """Write feature space expansion log."""
    log = f"Feature space expansion log (mode: {mode})\n"
    log += f"{'step':<30}{'feature_count':>15}\n"
    for step, count in space_log.items():
        log += f"{step:<30}{count:>15}\n"

    log_path = os.path.join(path, f"space_log_{mode}")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(log)
    print(f"Space log saved to {log_path}")


def _plot_lasso_result(y_true, y_pred, r2, path):
    """Plot y_pred vs y_real for LASSO result."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    threecolors = (
        np.array(
            [
                [57, 156, 102],
                [0, 128, 102],
                [77, 133, 189],
                [247, 144, 61],
                [89, 169, 90],
            ]
        )
        / 255.0
    )
    redcolor = np.array([255, 59, 59]) / 255.0

    fig, ax = plt.subplots(figsize=(9, 11))
    ax.set_facecolor("w")

    ax.plot(
        y_pred,
        y_true,
        "o",
        color=threecolors[0, :],
        markersize=6,
        markerfacecolor=threecolors[0, :],
        markeredgecolor=threecolors[0, :],
        label="Data",
    )

    x_max = max(y_pred) + 1
    y_max = max(y_true) + 1

    ax.plot(
        [-1, max(x_max, y_max)],
        [-1, max(x_max, y_max)],
        "-",
        color=redcolor,
        linewidth=4,
        label="Fit",
    )

    ax.set_xticks(np.arange(0, x_max + max(x_max // 5, 1), max(x_max // 5, 1)))
    ax.set_yticks(np.arange(0, y_max + max(y_max // 8, 1), max(y_max // 8, 1)))
    ax.set_xlim([-0.3, x_max])
    ax.set_ylim([-0.3, y_max])

    ax.set_xlabel(r"$q_{pre}$", fontsize=30, fontweight="normal", family="DejaVu Sans")
    ax.set_ylabel(r"$q_{real}$", fontsize=30, fontweight="normal", family="DejaVu Sans")

    ax.spines["bottom"].set_linewidth(2)
    ax.spines["left"].set_linewidth(2)
    ax.spines["top"].set_linewidth(2)
    ax.spines["right"].set_linewidth(2)

    ax.tick_params(
        axis="x",
        which="both",
        direction="in",
        length=6,
        width=2,
        labelsize=12,
        top=True,
    )
    ax.tick_params(
        axis="y",
        which="both",
        direction="in",
        length=6,
        width=2,
        labelsize=12,
        right=True,
    )
    ax.tick_params(
        axis="both", which="minor", bottom=False, top=False, left=False, right=False
    )
    ax.tick_params(axis="both", labelsize=25)
    ax.minorticks_on()

    ax.set_title(f"LASSO: R² = {r2:.4f}", fontsize=20)

    full_path = os.path.join(path, "fit_lasso.png")
    plt.savefig(full_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"LASSO plot saved to {full_path}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = os.getcwd()

    # Read data
    data = pd.read_csv(os.path.join(path, "data.csv"))
    focus = pd.read_csv(os.path.join(path, "focus.csv"))

    # Parse mode
    if len(sys.argv) > 1:
        mode = sys.argv[-1]
    else:
        mode = "lasso"

    if mode == "lasso":
        # LASSO with SIS pre-filtering (faster)
        run_lasso(data, focus, path, sis_n=200, alpha=0.001, use_sis=True)
    elif mode == "lasso_full":
        # LASSO on ALL features (no SIS, achieves R2>0.95)
        run_lasso(data, focus, path, sis_n=200, alpha=0.001, use_sis=False)
    else:
        run_single_feature(data, focus, device, path, mode, sis_n=10)


if __name__ == "__main__":
    main()
