# run_experiments.py

import argparse
import time
from datetime import datetime
import numpy as np
from scipy.special import softmax as softmax_np
from collections import defaultdict
import csv
from pathlib import Path
import torch
import json
import jax.numpy as jnp
from utility_cal.metrics import evaluate_all_metrics
from utility_cal.post_hoc_calibrator import IterativeUtilityCalibrator
from skopt import gp_minimize
from skopt.space import Real, Integer, Categorical

def load_model_data(model_path_str: str):
    """Loads model logits and labels from .pt or .npy files.
    Supports:
      - {dataset}_logits.pt / {dataset}_labels.pt
      - logits.pt / labels.pt
      - {dataset}_logits.npy / {dataset}_labels.npy
      - logits.npy / labels.npy
    """
    model_path = Path(model_path_str)
    dataset_name = None
    if "CIFAR100" in model_path.name.upper():
        dataset_name = "cifar100"
    elif "CIFAR10" in model_path.name.upper():
        dataset_name = "cifar10"
    elif "IMAGENET" in model_path.name.upper() or "ImageNet" in model_path.name:
        dataset_name = "imagenet"

    def to_numpy(x):
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    def try_load_pair(logits_path, labels_path, logits_loader, labels_loader):
        if logits_path.exists() and labels_path.exists():
            logits = logits_loader(logits_path)
            labels = labels_loader(labels_path)
            return to_numpy(logits), to_numpy(labels)
        return None

    # 1) Dataset-specific .pt
    if dataset_name:
        res = try_load_pair(
            model_path / f"{dataset_name}_logits.pt",
            model_path / f"{dataset_name}_labels.pt",
            torch.load,
            torch.load,
        )
        if res is not None:
            return res

    # 2) Any "*_logits.pt" with matching "*_labels.pt"
    for lp in sorted(model_path.glob("*_logits.pt")):
        prefix = lp.name[: -len("_logits.pt")]
        yp = model_path / f"{prefix}_labels.pt"
        res = try_load_pair(lp, yp, torch.load, torch.load)
        if res is not None:
            return res

    # 3) Plain "logits.pt" / "labels.pt"
    res = try_load_pair(
        model_path / "logits.pt",
        model_path / "labels.pt",
        torch.load,
        torch.load,
    )
    if res is not None:
        return res

    # 4) Dataset-specific .npy
    if dataset_name:
        res = try_load_pair(
            model_path / f"{dataset_name}_logits.npy",
            model_path / f"{dataset_name}_labels.npy",
            np.load,
            np.load,
        )
        if res is not None:
            return res

    # 5) Any "*_logits.npy" with matching "*_labels.npy"
    for lp in sorted(model_path.glob("*_logits.npy")):
        prefix = lp.name[: -len("_logits.npy")]
        yp = model_path / f"{prefix}_labels.npy"
        res = try_load_pair(lp, yp, np.load, np.load)
        if res is not None:
            return res

    # 6) Plain "logits.npy" / "labels.npy"
    res = try_load_pair(
        model_path / "logits.npy",
        model_path / "labels.npy",
        np.load,
        np.load,
    )
    if res is not None:
        return res

    raise FileNotFoundError(f"Could not find valid data files in {model_path_str}.")


def split_data(logits, labels, val_ratio=0.5, random_seed=42):
    """Splits data into calibration and test sets."""
    n_samples = len(logits)
    indices = np.random.RandomState(random_seed).permutation(n_samples)
    val_size = int(n_samples * val_ratio)
    val_indices, test_indices = indices[:val_size], indices[val_size:]
    return (logits[val_indices], labels[val_indices]), (
        logits[test_indices],
        labels[test_indices],
    )


def create_results_directory_structure(model_path_str, method_name):
    """Creates a directory to store results for a given method."""
    results_dir = Path(model_path_str) / "results" / method_name
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir


def save_calibration_outputs(
    method_results_dir, split_idx, test_probs_np, test_labels_np, metrics_dict
):
    """Saves probabilities, labels, and metrics for a single experiment split."""
    split_suffix = f"_{split_idx + 1}"
    np.save(method_results_dir / f"test_probs{split_suffix}.npy", test_probs_np)
    np.save(method_results_dir / f"test_labels{split_suffix}.npy", test_labels_np)
    with open(method_results_dir / f"metrics{split_suffix}.json", "w") as f:
        serializable_metrics = {
            k: (
                v.item()
                if hasattr(v, "item")
                else (v.tolist() if isinstance(v, (np.ndarray, jnp.ndarray)) else v)
            )
            for k, v in metrics_dict.items()
        }
        json.dump(serializable_metrics, f, indent=2)


# --- Main Experiment Execution ---
def run_experiments(args):
    np.random.seed(args.random_seed)
    script_verbose = args.verbose

    if script_verbose:
        print(f"Loading data from: {args.model_path}")
    all_logits_np, all_labels_np = load_model_data(args.model_path)
    n_total_samples, n_classes = all_logits_np.shape
    if script_verbose:
        print(f"Loaded {n_total_samples} samples with {n_classes} classes.")

    # Centralized patcher defaults + args
    PATCHER_DEFAULTS = {
        "stepsize_type": 'line_search',
        "fixed_stepsize_value": 0.1,
        "sampled_rank_num_utilities": 256,
        "sampled_rank_seed_base": 12345,
        "sampled_linear_num_utilities": 256,
        "sampled_linear_seed_base": 22345,
        "use_nonmonotone_armijo": True,
        "nonmonotone_window": 5,
    }

    calibrator_base_config = {
        "max_iters": args.max_iters_cal,
        "n_classes": n_classes,
        "inputs_are_probabilities": False,
        "verbose": script_verbose,
        "print_every_iters": args.print_every_iters,
        "n_samples_update_iter": args.n_samples_update_iter,
        "update_subsampling_seed_base": args.random_seed,
        "stepsize_type": args.stepsize_type or PATCHER_DEFAULTS["stepsize_type"],
        "fixed_stepsize_value": args.fixed_stepsize_value if hasattr(args, 'fixed_stepsize_value') else PATCHER_DEFAULTS["fixed_stepsize_value"],
        "sampled_rank_num_utilities": args.sampled_rank_num_utilities if hasattr(args, 'sampled_rank_num_utilities') else PATCHER_DEFAULTS["sampled_rank_num_utilities"],
        "sampled_rank_seed_base": args.sampled_rank_seed_base if hasattr(args, 'sampled_rank_seed_base') else PATCHER_DEFAULTS["sampled_rank_seed_base"],
        "sampled_linear_num_utilities": args.sampled_linear_num_utilities if hasattr(args, 'sampled_linear_num_utilities') else PATCHER_DEFAULTS["sampled_linear_num_utilities"],
        "sampled_linear_seed_base": args.sampled_linear_seed_base if hasattr(args, 'sampled_linear_seed_base') else PATCHER_DEFAULTS["sampled_linear_seed_base"],
        "use_nonmonotone_armijo": args.use_nonmonotone_armijo if hasattr(args, 'use_nonmonotone_armijo') else PATCHER_DEFAULTS["use_nonmonotone_armijo"],
        "nonmonotone_window": args.nonmonotone_window if hasattr(args, 'nonmonotone_window') else PATCHER_DEFAULTS["nonmonotone_window"],
    }

    calibrator_configs = {}
    utility_type_map = {
        "cw": ("class_wise", "PostHocUC_CW"),
        "tk": ("top_k", "PostHocUC_TopK"),
        "union": ("union_cw_topk", "PostHocUC_Union"),
        # New: sampled rank utilities (union_sampling)
        "samp": ("union_sampling", "PostHocUC_Sampling"),
        # New: sampled linear utilities (union_sampling_linear)
        "samp_lin": ("union_sampling_linear", "PostHocUC_SamplingLinear"),
        # New: union_all across cw, topK, sampled rank, sampled linear
        "all": ("union_all", "PostHocUC_All"),
    }

    for utype_shortcode in args.utility_types:  # Use the list from args
        actual_utility_type, name_prefix = utility_type_map[utype_shortcode]
        method_name = (
            f"{name_prefix}_iters{args.max_iters_cal}_step_{args.stepsize_type}"
        )
        if args.stepsize_type == "fixed":
            method_name += f"_{args.fixed_stepsize_value}"
        if args.n_samples_update_iter is not None:
            method_name += f"_sub{args.n_samples_update_iter}"
        if actual_utility_type == "union_sampling":
            method_name += f"_R{args.sampled_rank_num_utilities}"
        elif actual_utility_type == "union_sampling_linear":
            method_name += f"_L{args.sampled_linear_num_utilities}"
        elif actual_utility_type == "union_all":
            method_name += f"_R{args.sampled_rank_num_utilities}_L{args.sampled_linear_num_utilities}"
        # Mark tuned runs distinctly to avoid directory name collisions
        if args.tune_first and args.stepsize_type == "line_search":
            method_name += "_Tuned"

        calibrator_configs[method_name] = {
            **calibrator_base_config,
            "utility_class_type": actual_utility_type,
        }

    aggregated_results = defaultdict(lambda: defaultdict(list))

    for split_idx in range(args.n_splits):
        if script_verbose:
            print(f"\n--- Running Split {split_idx + 1}/{args.n_splits} ---")
        split_seed = args.random_seed + split_idx
        (cal_logits, cal_labels), (test_logits, test_labels) = split_data(
            all_logits_np,
            all_labels_np,
            val_ratio=args.val_ratio,
            random_seed=split_seed,
        )
        tuned_ls_init = None
        tuned_ls_beta = None
        tuned_use_nonmonotone_armijo = None
        if args.tune_first and args.stepsize_type == "line_search":
            # Simple inner CV tuner on the calibration set for this split
            def brier_np(probs, y):
                y_onehot = (np.arange(n_classes)[None, :] == y[:, None]).astype(np.float32)
                return float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))

            rng = np.random.RandomState(split_seed + 777)
            folds = []
            for k in range(args.tune_cv_folds):
                idx = rng.permutation(len(cal_logits))
                v = int(len(cal_logits) * args.tune_val_ratio)
                val_idx, tr_idx = idx[:v], idx[v:]
                X_tr, y_tr = cal_logits[tr_idx], cal_labels[tr_idx]
                X_vl, y_vl = cal_logits[val_idx], cal_labels[val_idx]
                folds.append((X_tr, y_tr, X_vl, y_vl))

            def objective(x):
                ls_init_step, ls_backtrack_beta, armijo_policy = x
                improvements = []
                for (X_tr, y_tr, X_vl, y_vl) in folds:
                    baseline = softmax_np(X_vl, axis=1)
                    calibrator = IterativeUtilityCalibrator(
                        max_iters=args.max_iters_cal,
                        n_classes=n_classes,
                        inputs_are_probabilities=False,
                        verbose=True,
                        print_every_iters=args.print_every_iters,
                        n_samples_update_iter=args.n_samples_update_iter,
                        update_subsampling_seed_base=args.random_seed,
                        stepsize_type="line_search",
                        ls_init_step=ls_init_step,
                        ls_backtrack_beta=ls_backtrack_beta,
                        use_nonmonotone_armijo=(armijo_policy == "nonmonotone"),
                        nonmonotone_window=5,
                    )
                    calibrator.utility_class_type = "union_cw_topk"
                    patched_val = calibrator.fit(X_tr, y_tr, X_vl)
                    improvements.append(brier_np(baseline, y_vl) - brier_np(patched_val, y_vl))
                return -float(np.mean(improvements))

            res = gp_minimize(
                objective,
                [
                    Real(0.05, 2.0, prior="log-uniform"),
                    Real(0.5, 0.95),
                    Categorical(["monotone", "nonmonotone"]),
                ],
                n_calls=args.tune_n_calls,
                random_state=split_seed,
            )
            tuned_ls_init, tuned_ls_beta, tuned_armijo = res.x
            tuned_use_nonmonotone_armijo = (tuned_armijo == "nonmonotone")
            if script_verbose:
                print(f"Tuned LS params (split {split_idx+1}): ls_init={tuned_ls_init:.3g}, beta={tuned_ls_beta:.3f}, armijo={tuned_armijo}")


        if cal_logits.shape[0] == 0 or test_logits.shape[0] == 0:
            print(
                f"Skipping split {split_idx+1} due to empty calibration or test set after splitting."
            )
            continue

        X_cal_fit, Y_cal_fit = cal_logits, cal_labels
        if args.n_samples_cal_overall is not None and args.n_samples_cal_overall < len(
            cal_logits
        ):
            if script_verbose:
                print(
                    f"Subsampling full calibration data to {args.n_samples_cal_overall} samples for this split."
                )
            if args.n_samples_cal_overall == 0:
                print(
                    "Warning: n_samples_cal_overall is 0. Skipping fitting for this split."
                )
                continue
            cal_indices = np.random.choice(
                len(cal_logits), args.n_samples_cal_overall, replace=False
            )
            X_cal_fit, Y_cal_fit = cal_logits[cal_indices], cal_labels[cal_indices]

        if X_cal_fit.shape[0] == 0:
            print(
                "Warning: Calibration set for fit is empty after overall subsampling. Skipping fitting for this split."
            )
            continue

        if script_verbose:
            print(
                f"Cal set for fit: {X_cal_fit.shape[0]}, Test set: {test_logits.shape[0]}"
            )

        uncal_probs = softmax_np(test_logits, axis=1)
        uncal_metrics = evaluate_all_metrics(
            uncal_probs, test_labels, n_classes, "Uncalibrated"
        )
        print(
            f"\nSplit {split_idx+1} - Uncalibrated Test Metrics:",
            {m: f"{v:.4f}" for m, v in uncal_metrics.items()},
        )
        for m, v in uncal_metrics.items():
            aggregated_results["Uncalibrated"][m].append(v)
        save_calibration_outputs(
            create_results_directory_structure(args.model_path, "Uncalibrated"),
            split_idx,
            uncal_probs,
            test_labels,
            uncal_metrics,
        )

        for method_name, config in calibrator_configs.items():
            if script_verbose:
                print(f"\n--- Calibrating with: {method_name} ---")
            start_time = time.time()
            method_dir = create_results_directory_structure(
                args.model_path, method_name
            )
            cfg = dict(config)
            if tuned_ls_init is not None and tuned_ls_beta is not None and cfg.get("stepsize_type") == "line_search":
                cfg["ls_init_step"] = tuned_ls_init
                cfg["ls_backtrack_beta"] = tuned_ls_beta
                if tuned_use_nonmonotone_armijo is not None:
                    cfg["use_nonmonotone_armijo"] = bool(tuned_use_nonmonotone_armijo)
            calibrator = IterativeUtilityCalibrator(**cfg)

            if script_verbose:
                print("Fitting calibrator and transforming test data simultaneously...")
            calibrated_probs_test_np = calibrator.fit(X_cal_fit, Y_cal_fit, test_logits)

            if script_verbose:
                print("\nEvaluating calibrated model on test set...")
            metrics = evaluate_all_metrics(
                calibrated_probs_test_np, test_labels, n_classes, method_name
            )
            print(
                f"Split {split_idx+1} - {method_name} Test Metrics:",
                {m: f"{v:.4f}" for m, v in metrics.items()},
            )
            for m, v in metrics.items():
                aggregated_results[method_name][m].append(v)
            save_calibration_outputs(
                method_dir, split_idx, calibrated_probs_test_np, test_labels, metrics
            )
            if script_verbose:
                print(f"Finished {method_name} in {time.time() - start_time:.2f}s")

    final_summary = defaultdict(dict)
    for method, metrics_lists in aggregated_results.items():
        for metric, values in metrics_lists.items():
            if not values:
                mean, std, max_dev = np.nan, np.nan, np.nan
            else:
                mean, std = np.mean(values), np.std(values)
                max_dev = np.max(values) - np.min(values) if len(values) > 1 else 0.0
            final_summary[method][metric] = {
                "mean": float(mean),
                "std": float(std),
                "max_dev": float(max_dev),
            }

    print("\n--- Aggregated Results (Mean ± Std (Max Deviation)) ---")
    all_metrics_names = sorted(
        list(set(k for v in final_summary.values() for k in v.keys()))
    )
    header = ["Method"] + all_metrics_names
    col_w = 45  # Increased col_width for potentially longer method names
    print(
        "Method".ljust(col_w)
        + " | "
        + " | ".join(m.ljust(col_w) for m in all_metrics_names)
    )
    print("-" * (col_w + 3 + (col_w + 3) * len(all_metrics_names) - 3))
    for method in sorted(final_summary.keys()):
        parts = [method.ljust(col_w)]
        for metric_name in all_metrics_names:
            if metric_name in final_summary[method] and not np.isnan(
                final_summary[method][metric_name]["mean"]
            ):
                stats = final_summary[method][metric_name]
                parts.append(
                    f"{stats['mean']:.4f} ± {stats['std']:.4f} (md: {stats['max_dev']:.4f})".ljust(
                        col_w
                    )
                )
            else:
                parts.append("N/A".ljust(col_w))
        print(" | ".join(parts))

    summary_csv_filename = f"summary_posthoc_uc_{Path(args.model_path).name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    summary_csv_path = Path(args.model_path) / "results" / summary_csv_filename
    with open(summary_csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for method in sorted(final_summary.keys()):
            row = [method]
            for m_name in all_metrics_names:
                if m_name in final_summary[method] and not np.isnan(
                    final_summary[method][m_name]["mean"]
                ):
                    s = final_summary[method][m_name]
                    row.append(
                        f"{s['mean']:.4f} +/- {s['std']:.4f} (md: {s['max_dev']:.4f})"
                    )
                else:
                    row.append("N/A")
            writer.writerow(row)
    print(f"\nSummary results saved to: {summary_csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="PostHoc Utility Calibration Experiments"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="./logits/ViT_Base_P16_224_ImageNet1k",
        help="Path to model dir.",
    )
    parser.add_argument(
        "--n-splits", type=int, default=5, help="Num random train/test splits."
    )
    parser.add_argument(
        "--val-ratio", type=float, default=0.7, help="Ratio for calibration set."
    )
    parser.add_argument(
        "--n-samples-cal-overall",
        type=int,
        default=None,
        help="Num samples for the initial calibration split. Default: all of val_ratio.",
    )
    parser.add_argument(
        "--n-samples-update-iter",
        type=int,
        default=10000,
        help="Num samples from cal set for each iteration's update. Default: 500.",
    )
    parser.add_argument(
        "--max-iters-cal", type=int, default=200, help="Max iterations for calibrator."
    )
    parser.add_argument(
        "--print-every-iters",
        type=int,
        default=10,
        help="Print metrics every N iters in fit.",
    )
    parser.add_argument("--random-seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=True,
        help="Enable verbose output (quiet by default).",
    )
    parser.add_argument(
        "--stepsize-type",
        type=str,
        default="line_search",
        choices=["dynamic_alpha", "line_search", "fixed"],
        help="Type of stepsize calculation.",
    )
    parser.add_argument(
        "--fixed-stepsize-value",
        type=float,
        default=0.1,
        help="Value for fixed stepsize if stepsize_type is 'line_search'.",
    )
    # Tuning controls
    parser.add_argument(
        "--tune-first",
        dest="tune_first",
        action="store_true",
        help="Run inner tuning of line-search params before patching (default on).",
    )
    parser.add_argument(
        "--no-tune-first",
        dest="tune_first",
        action="store_false",
        help="Disable tuning and use provided/default LS params.",
    )
    parser.set_defaults(tune_first=True)
    parser.add_argument("--tune-n-calls", type=int, default=100)
    parser.add_argument("--tune-cv-folds", type=int, default=3)
    parser.add_argument("--tune-val-ratio", type=float, default=0.5)
    parser.add_argument(
        "--utility-types",
        nargs="*",
        default=["all"],
        choices=["cw", "tk", "union", "samp", "samp_lin", "all"],
        help=(
            "Types of utility classes for calibrator: cw (class-wise), tk (top-k), "
            "union (union_cw_topk), samp (union_sampling over sampled rank utilities), "
            "samp_lin (union_sampling_linear over sampled linear utilities), all (union_all). "
            "Default: ['all']."
        ),
    )
    parser.add_argument(
        "--sampled-rank-num-utilities",
        type=int,
        default=256,
        help="Number of sampled rank utility vectors per iteration for union_sampling.",
    )
    parser.add_argument(
        "--sampled-rank-seed-base",
        type=int,
        default=12345,
        help="Base RNG seed for sampling rank utilities per iteration for union_sampling.",
    )
    parser.add_argument(
        "--sampled-linear-num-utilities",
        type=int,
        default=256,
        help="Number of sampled linear utility vectors per iteration for union_sampling_linear.",
    )
    parser.add_argument(
        "--sampled-linear-seed-base",
        type=int,
        default=22345,
        help="Base RNG seed for sampling linear utilities per iteration for union_sampling_linear.",
    )
    # Nonmonotone Armijo guard settings
    parser.add_argument(
        "--nonmonotone-window",
        type=int,
        default=5,
        help="Window size for nonmonotone Armijo reference (max over last K Brier values).",
    )
    parser.add_argument(
        "--use-nonmonotone-armijo",
        dest="use_nonmonotone_armijo",
        action="store_true",
        help="Enable nonmonotone Armijo guard (default).",
    )
    parser.add_argument(
        "--no-use-nonmonotone-armijo",
        dest="use_nonmonotone_armijo",
        action="store_false",
        help="Disable nonmonotone Armijo guard.",
    )
    parser.set_defaults(use_nonmonotone_armijo=True)
    # Pre-temperature scaling
    parser.add_argument(
        "--pre-temperature-scaling",
        dest="pre_temperature_scaling",
        action="store_true",
        help="Apply temperature scaling on logits before post-hoc calibration (default).",
    )
    parser.add_argument(
        "--no-pre-temperature-scaling",
        dest="pre_temperature_scaling",
        action="store_false",
        help="Do not run pre temperature scaling.",
    )
    parser.set_defaults(pre_temperature_scaling=True)

    args = parser.parse_args()
    run_experiments(args)
