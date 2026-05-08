"""
Enhanced feature expansion module for symbolic regression.

Compared to the original expansion.py, this version adds:
  - More power exponents (1/4, 4, -2, 2/3, 3/2)
  - Exponential transforms: exp(x), exp(-x)
  - Logarithmic transforms: log(x), log(x+1)
  - Ternary (3-way) combinations
  - Space size tracking after each expansion step
"""

import pandas as pd
import numpy as np
import itertools
from numpy.typing import NDArray as ND


def expand(
    ori_data: pd.DataFrame,
    powers=None,
    use_exp: bool = True,
    use_log: bool = True,
    use_binary: bool = True,
    use_ternary: bool = True,
    verbose: bool = True,
):
    """
    Enhanced feature expansion with configurable operations.

    Parameters
    ----------
    ori_data : pd.DataFrame
        Original feature data.
    powers : list of float, optional
        Power exponents to apply. Default: [1/2, 2, 1/3, 3, 1/4, 4, -1, -2, 2/3, 3/2]
    use_exp : bool
        Whether to add exp(x) and exp(-x) transforms.
    use_log : bool
        Whether to add log(x) and log(x+1) transforms.
    use_binary : bool
        Whether to add binary (pairwise) combinations.
    use_ternary : bool
        Whether to add ternary (3-way) combinations.
    verbose : bool
        Whether to print space size after each step.

    Returns
    -------
    pd.DataFrame
        Expanded feature DataFrame.
    dict
        Space size log: {step_name: feature_count}.
    """
    if powers is None:
        powers = [1 / 2, 2, 1 / 3, 3, 1 / 4, 4, -1, -2, 2 / 3, 3 / 2]

    space_log = {}

    # --- Step 0: Original features ---
    out_num = ori_data.to_numpy()
    out_str = ori_data.columns.to_numpy()
    n_original = out_num.shape[1]
    space_log["0_original"] = n_original
    if verbose:
        print(f"[Step 0] Original features: {n_original}")

    # Convert to list of per-feature groups
    # Each group: (num_array, name_array) for one original feature + its transforms
    num_groups = list(np.hsplit(out_num, out_num.shape[1]))
    str_groups = list(np.hsplit(out_str, out_str.shape[0]))

    # --- Step 1: Power transforms ---
    for idx in range(len(num_groups)):
        num_base = num_groups[idx].copy()
        str_base = str_groups[idx].copy()

        for p in powers:
            num_p, str_p = _power(num_base, str_base, p)
            num_groups[idx] = np.hstack((num_groups[idx], num_p))
            str_groups[idx] = np.hstack((str_groups[idx], str_p))

    # Count after power transforms
    total_after_power = sum(g.shape[1] if g.ndim == 2 else 1 for g in num_groups)
    space_log["1_power_transforms"] = total_after_power
    if verbose:
        print(
            f"[Step 1] After power transforms ({len(powers)} exponents): {total_after_power}"
        )

    # --- Step 2: Exponential transforms (only on ORIGINAL features to avoid overflow) ---
    _EXP_CLIP = 10
    if use_exp:
        for idx in range(n_original):
            num_base = num_groups[idx]
            str_base = str_groups[idx]

            # Only take the first column (the original feature before power transforms)
            orig_col = num_base[:, 0:1]
            orig_name = str_base[0]

            # exp(x) and exp(-x) with clipping
            orig_clipped = np.clip(orig_col, -_EXP_CLIP, _EXP_CLIP)
            num_exp_pos = np.exp(orig_clipped)
            str_exp_pos = np.array([f"exp({orig_name})"])

            num_exp_neg = np.exp(-orig_clipped)
            str_exp_neg = np.array([f"exp(-{orig_name})"])

            num_groups[idx] = np.hstack((num_groups[idx], num_exp_pos, num_exp_neg))
            str_groups[idx] = np.hstack((str_groups[idx], str_exp_pos, str_exp_neg))

        total_after_exp = sum(g.shape[1] for g in num_groups)
        space_log["2_exp_transforms"] = total_after_exp
        if verbose:
            n_exp_features = total_after_exp - total_after_power
            print(
                f"[Step 2] After exp transforms (original features only): {total_after_exp} (+{n_exp_features})"
            )

    # --- Step 3: Logarithmic transforms (only on ORIGINAL features) ---
    if use_log:
        for idx in range(n_original):
            num_base = num_groups[idx]
            str_base = str_groups[idx]

            # Only take the first column (the original feature)
            orig_col = num_base[:, 0:1]
            orig_name = str_base[0]

            # log(x) and log(x+1)
            num_log = np.log(np.clip(orig_col, 1e-10, None))
            str_log = np.array([f"log({orig_name})"])

            num_log1p = np.log1p(np.clip(orig_col, 0, None))
            str_log1p = np.array([f"log({orig_name}+1)"])

            num_groups[idx] = np.hstack((num_groups[idx], num_log, num_log1p))
            str_groups[idx] = np.hstack((str_groups[idx], str_log, str_log1p))

        total_after_log = sum(g.shape[1] for g in num_groups)
        space_log["3_log_transforms"] = total_after_log
        if verbose:
            n_log_features = (
                total_after_log - total_after_exp
                if use_exp
                else total_after_log - total_after_power
            )
            print(
                f"[Step 3] After log transforms (original features only): {total_after_log} (+{n_log_features})"
            )

    # --- Step 4: Binary (pairwise) combinations ---
    if use_binary:
        n_groups = len(num_groups)
        combinations = list(itertools.combinations(range(n_groups), 2))
        for combo in combinations:
            idx1, idx2 = combo
            num_c, str_c = _combine(
                num_groups[idx1],
                num_groups[idx2],
                str_groups[idx1],
                str_groups[idx2],
            )
            num_groups.append(num_c)
            str_groups.append(str_c)

        total_after_binary = sum(g.shape[1] for g in num_groups)
        space_log["4_binary_combinations"] = total_after_binary
        if verbose:
            n_binary_features = total_after_binary - (
                total_after_log if use_log else total_after_power
            )
            print(
                f"[Step 4] After binary combinations ({len(combinations)} pairs): {total_after_binary} (+{n_binary_features})"
            )

    # --- Step 5: Ternary (3-way) combinations ---
    # Only combine ORIGINAL feature groups (not binary-combination groups)
    # to avoid combinatorial explosion
    if use_ternary:
        n_original = n_original  # number of original feature groups
        ternary_combos = list(itertools.combinations(range(n_original), 3))
        skipped = 0
        total_ternary_features = 0
        for combo in ternary_combos:
            idx1, idx2, idx3 = combo
            num_c, str_c = _combine_ternary(
                num_groups[idx1],
                num_groups[idx2],
                num_groups[idx3],
                str_groups[idx1],
                str_groups[idx2],
                str_groups[idx3],
            )
            if num_c.shape[1] == 0:
                skipped += 1
                continue
            num_groups.append(num_c)
            str_groups.append(str_c)
            total_ternary_features += num_c.shape[1]

        total_after_ternary = sum(g.shape[1] for g in num_groups)
        space_log["5_ternary_combinations"] = total_after_ternary
        if verbose:
            n_ternary_added = total_after_ternary - (
                total_after_binary
                if use_binary
                else total_after_log
                if use_log
                else total_after_power
            )
            print(
                f"[Step 5] After ternary combinations ({len(ternary_combos)} triples"
                f"{f', {skipped} skipped' if skipped else ''}): "
                f"{total_after_ternary} (+{n_ternary_added})"
            )

    # --- Assemble final DataFrame ---
    out_num_all = np.hstack(num_groups)
    out_str_all = np.hstack(str_groups)
    out_data = pd.DataFrame(out_num_all, columns=out_str_all)

    # Remove columns with NaN, Inf, zero variance, or extreme values
    before_clean = out_data.shape[1]
    # 1) Remove NaN and Inf columns
    out_data = out_data.loc[
        :, ~(out_data.isna().any() | out_data.apply(np.isinf).any())
    ]
    # 2) Remove columns with zero or near-zero variance (constant columns)
    variances = out_data.var(axis=0)
    out_data = out_data.loc[:, variances > 1e-20]
    # 3) Remove columns with extreme absolute values (overflow remnants)
    max_abs = out_data.abs().max(axis=0)
    out_data = out_data.loc[:, max_abs < 1e10]
    # 4) Remove duplicates
    out_data = out_data.loc[:, ~out_data.columns.duplicated()]
    after_clean = out_data.shape[1]
    space_log["6_after_cleanup"] = after_clean
    if verbose:
        removed = before_clean - after_clean
        print(
            f"[Step 6] After cleanup (removed {removed} invalid/duplicate columns): {after_clean}"
        )

    return out_data, space_log


def _power(in_num: ND, in_name: ND, p):
    """Apply power transform to features."""
    if len(in_num.shape) == 1:
        in_num = in_num.reshape(-1, 1)

    out_num = np.power(in_num, p)
    out_name = [f"({n}**{p})" for n in in_name]

    return out_num, out_name


def _combine(in_num1: ND, in_num2: ND, in_name1: ND, in_name2: ND):
    """Binary (pairwise) combination: element-wise multiplication."""
    if len(in_num1.shape) == 1:
        in_num1 = in_num1.reshape(-1, 1)
    if len(in_num2.shape) == 1:
        in_num2 = in_num2.reshape(-1, 1)

    num_datapoints = in_num1.shape[0]
    num_featurevars = in_num1.shape[1] * in_num2.shape[1]

    out_num = np.zeros((num_datapoints, num_featurevars))
    out_name = [""] * num_featurevars

    idx = 0
    for i in range(in_num1.shape[1]):
        for j in range(in_num2.shape[1]):
            out_num[:, idx] = in_num1[:, i] * in_num2[:, j]
            out_name[idx] = f"({in_name1[i]}*{in_name2[j]})"
            idx += 1

    return out_num, out_name


def _combine_ternary(
    in_num1: ND, in_num2: ND, in_num3: ND, in_name1: ND, in_name2: ND, in_name3: ND
):
    """Ternary (3-way) combination: element-wise multiplication of three groups."""
    if len(in_num1.shape) == 1:
        in_num1 = in_num1.reshape(-1, 1)
    if len(in_num2.shape) == 1:
        in_num2 = in_num2.reshape(-1, 1)
    if len(in_num3.shape) == 1:
        in_num3 = in_num3.reshape(-1, 1)

    num_datapoints = in_num1.shape[0]
    num_featurevars = in_num1.shape[1] * in_num2.shape[1] * in_num3.shape[1]

    # Memory guard: skip if product is too large
    if num_featurevars > 5_000_000:
        return np.empty((num_datapoints, 0)), np.array([])

    out_num = np.zeros((num_datapoints, num_featurevars))
    out_name = [""] * num_featurevars

    idx = 0
    for i in range(in_num1.shape[1]):
        for j in range(in_num2.shape[1]):
            for k in range(in_num3.shape[1]):
                out_num[:, idx] = in_num1[:, i] * in_num2[:, j] * in_num3[:, k]
                out_name[idx] = f"({in_name1[i]}*{in_name2[j]}*{in_name3[k]})"
                idx += 1

    return out_num, out_name
