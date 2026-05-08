"""
Experiment runner: progressively add expansion operations and record
feature space size + best R² for each configuration.
"""

import pandas as pd
import numpy as np
import torch
import os
import sys
import json
import time

# Project modules
from expansion_v2 import expand
from sis_ana import sis
from coefficients_fitting import fit
from result_sorting import sort_result


def run_experiment(data, focus, device, expansion_config, sis_top_n=10):
    """
    Run one experiment with a given expansion configuration.

    Returns
    -------
    dict with keys: space_log, best_r2, top_results
    """
    data_expanded, space_log = expand(data, **expansion_config, verbose=True)

    # SIS filtering
    data_sis = sis(data_expanded, focus.to_numpy(), sis_top_n)

    # Coefficient fitting (analytical = fast & optimal for linear models)
    r2_list, coef_list, loss_list = fit(
        data_sis, focus.to_numpy(), device, mode="analyze"
    )

    # Sort results
    results = sort_result(
        data_sis.to_numpy(),
        data_sis.columns.to_numpy(),
        r2_list,
        coef_list,
        loss_list,
        sis_top_n,
    )

    best_r2 = results[0].get_r2()
    best_model = results[0].get_full_name()

    # Collect top-N results
    top_results = []
    for r in results[: min(5, len(results))]:
        top_results.append(
            {
                "r2": r.get_r2(),
                "loss": r.get_loss(),
                "score": r.get_score(),
                "model": r.get_full_name(),
            }
        )

    return {
        "space_log": space_log,
        "best_r2": best_r2,
        "best_model": best_model,
        "top_results": top_results,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    path = os.getcwd()
    data = pd.read_csv(os.path.join(path, "data.csv"))
    focus = pd.read_csv(os.path.join(path, "focus.csv"))

    # Define progressive expansion configs
    configs = [
        {
            "name": "Config A: Original (power only, no combos)",
            "params": {
                "powers": [1 / 2, 2, 1 / 3, 3, -1],
                "use_exp": False,
                "use_log": False,
                "use_binary": False,
                "use_ternary": False,
            },
        },
        {
            "name": "Config B: Powers + Binary combos (original scope)",
            "params": {
                "powers": [1 / 2, 2, 1 / 3, 3, -1],
                "use_exp": False,
                "use_log": False,
                "use_binary": True,
                "use_ternary": False,
            },
        },
        {
            "name": "Config C: Powers + Binary + Ternary",
            "params": {
                "powers": [1 / 2, 2, 1 / 3, 3, -1],
                "use_exp": False,
                "use_log": False,
                "use_binary": True,
                "use_ternary": True,
            },
        },
        {
            "name": "Config D: Powers + Exp + Log + Binary",
            "params": {
                "powers": [1 / 2, 2, 1 / 3, 3, -1],
                "use_exp": True,
                "use_log": True,
                "use_binary": True,
                "use_ternary": False,
            },
        },
        {
            "name": "Config E: Powers + Exp + Log + Binary + Ternary",
            "params": {
                "powers": [1 / 2, 2, 1 / 3, 3, -1],
                "use_exp": True,
                "use_log": True,
                "use_binary": True,
                "use_ternary": True,
            },
        },
        {
            "name": "Config F: Extended powers + Exp + Log + Binary + Ternary",
            "params": {
                "powers": [1 / 2, 2, 1 / 3, 3, 1 / 4, 4, -1, -2, 2 / 3, 3 / 2],
                "use_exp": True,
                "use_log": True,
                "use_binary": True,
                "use_ternary": True,
            },
        },
    ]

    all_results = []

    for cfg in configs:
        print("=" * 70)
        print(f"  {cfg['name']}")
        print("=" * 70)

        t0 = time.time()
        try:
            result = run_experiment(data, focus, device, cfg["params"], sis_top_n=20)
            elapsed = time.time() - t0
            result["elapsed_sec"] = round(elapsed, 2)
            result["config_name"] = cfg["name"]
            result["config_params"] = cfg["params"]
            all_results.append(result)

            print(f"\n  >>> Best R² = {result['best_r2']:.4f}")
            print(f"  >>> Best model = {result['best_model']}")
            print(f"  >>> Time: {elapsed:.2f}s\n")

        except MemoryError:
            print("  >>> SKIPPED: Out of memory\n")
            all_results.append(
                {
                    "config_name": cfg["name"],
                    "config_params": cfg["params"],
                    "error": "MemoryError",
                }
            )
        except Exception as e:
            print(f"  >>> ERROR: {e}\n")
            all_results.append(
                {
                    "config_name": cfg["name"],
                    "config_params": cfg["params"],
                    "error": str(e),
                }
            )

    # Save summary
    summary_path = os.path.join(path, "experiment_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nSummary saved to {summary_path}")

    # Print comparison table
    print("\n" + "=" * 70)
    print("  COMPARISON TABLE")
    print("=" * 70)
    print(f"{'Config':<55} {'Features':>10} {'Best R²':>10} {'Time(s)':>10}")
    print("-" * 85)
    for r in all_results:
        if "error" in r:
            print(f"{r['config_name']:<55} {'ERROR':>10} {'ERROR':>10} {'-':>10}")
        else:
            final_count = list(r["space_log"].values())[-1]
            print(
                f"{r['config_name']:<55} {final_count:>10} {r['best_r2']:>10.4f} {r['elapsed_sec']:>10.2f}"
            )


if __name__ == "__main__":
    main()
