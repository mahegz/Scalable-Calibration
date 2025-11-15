import numpy as np
import json
import csv
from pathlib import Path
from collections import defaultdict
import argparse
from datetime import datetime
import torch
import jax


def format_result_with_std(mean, std):
    """Format result with mean and standard deviation, using 3 significant figures"""
    # Use numpy's around function with decimals=-3 to get 3 significant figures
    mean_sig = float(f"{mean:.3g}")
    std_sig = float(f"{std:.3g}")
    return f"{mean_sig} ± {std_sig}"


def format_result_with_sem(mean, std, n, multiplier=2.0):
    """Format result with mean and (multiplier * standard error), using 3 significant figures.

    The standard error is computed as std / sqrt(n). By default, multiplier=2.0 to show ~95% CI width.
    """
    # Guard against invalid n or std
    if n is None or n <= 0 or not np.isfinite(std):
        interval = float("nan")
    else:
        sem = std / np.sqrt(n)
        interval = multiplier * sem
    mean_sig = float(f"{mean:.3g}")
    interval_sig = float(f"{interval:.3g}") if np.isfinite(interval) else float("nan")
    return f"{mean_sig} ± {interval_sig}"


def load_metrics_from_json(metrics_file):
    """Load metrics from a JSON file and return as a dictionary"""
    with open(metrics_file, "r") as f:
        return json.load(f)


def _standardize_metric_names(metrics_dict):
    """Normalize metric key names across sources to align CSV headers.

    Maps common synonyms to a canonical set, e.g., 'accuracy' -> 'acc', 'brier_score' -> 'brier'.
    If both the canonical and synonym exist, prefer the canonical value and drop the synonym.
    """
    if not isinstance(metrics_dict, dict):
        return metrics_dict
    mapping = {
        "accuracy": "acc",
        "brier_score": "brier",
    }
    standardized = dict(metrics_dict)
    for old_key, new_key in mapping.items():
        if old_key in standardized:
            # Only move if canonical key is absent
            if new_key not in standardized:
                standardized[new_key] = standardized[old_key]
            # Remove the old synonym key to avoid duplicate columns later
            standardized.pop(old_key, None)
    return standardized


def _compute_um_metrics(probs_np, labels_np):
    """Compute uncertainty measures (acc, top1/cw ECEs, Brier, NLL)."""
    from uncertainty_measures import get_uncertainty_measures

    probs_t = torch.from_numpy(probs_np)
    labels_t = torch.from_numpy(labels_np)
    return get_uncertainty_measures(probs_t, labels_t)


def _compute_uc_metrics(probs_np, labels_np, use_subsampling=True, max_samples=1000, num_subsamples=5, seed=42):
    """Compute UC metrics (top-class, class-wise, top-k overall)."""
    from utility_cal.util_rank import calculate_uc_top_class, calculate_uc_top_k_overall
    from utility_cal.util_linear import calculate_uc_class_wise
    from utility_cal.util_dcg import calculate_uc_dcg_distribution
    from utility_cal.util_word2vec import calculate_uc_word2vec

    uc_top_class_err, _, _, _ = calculate_uc_top_class(
        probs_np,
        labels_np,
        use_subsampling=use_subsampling,
        max_samples=max_samples,
        num_subsamples=num_subsamples,
        seed=seed,
    )
    uc_class_wise_err, _, _, _, _ = calculate_uc_class_wise(
        probs_np,
        labels_np,
        use_subsampling=use_subsampling,
        max_samples=max_samples,
        num_subsamples=num_subsamples,
        seed=seed,
    )
    uc_top_k_err, _, _, _, _ = calculate_uc_top_k_overall(
        probs_np,
        labels_np,
        use_subsampling=use_subsampling,
        max_samples=max_samples,
        num_subsamples=num_subsamples,
        seed=seed,
    )
    # DCG (worst over fixed gamma grid)
    uc_metrics = {
        "uc_top_class": float(uc_top_class_err),
        "uc_class_wise": float(uc_class_wise_err),
        "uc_top_k_overall": float(uc_top_k_err),
    }

    try:
        _sorted_errs, uc_dcg_worst, _gamma, _vmin, _vmax = calculate_uc_dcg_distribution(
            jax.random.PRNGKey(0),
            probs_np,
            labels_np,
            use_subsampling=use_subsampling,
        )
        uc_metrics["uc_dcg"] = float(uc_dcg_worst)
    except Exception as e:
        # Non-fatal; skip if DCG fails
        pass

    # Word2Vec (only when C == 1000)
    try:
        if int(probs_np.shape[1]) == 1000:
            uc_w2v_err, _vmin_w, _vmax_w, _example_vec_u = calculate_uc_word2vec(
                probs_np,
                labels_np,
                use_subsampling=use_subsampling,
                max_samples=max_samples,
                num_subsamples=num_subsamples,
                seed=seed,
            )
            uc_metrics["uc_word2vec"] = float(uc_w2v_err)
    except Exception:
        # Non-fatal; skip if W2V fails (e.g., model unavailable)
        pass

    return uc_metrics


def get_split_index(filename):
    """Extract split index from filename (e.g., 'metrics_1.json' -> 1)"""
    try:
        # Handle both naming patterns: metrics_1.json and metrics1.json
        name = filename.stem
        if "_" in name:
            return int(name.split("_")[-1])
        else:
            # Extract numeric part from the end of the name
            return int("".join(filter(str.isdigit, name[-2:])))
    except (ValueError, IndexError):
        return None


def evaluate_calibration_results(model_dir):
    """
    Evaluate calibration results across all splits for all methods.

    Args:
        model_dir: Path to the model directory containing results/

    Returns:
        Dictionary containing aggregated results for each method
    """
    results_dir = Path(model_dir) / "results"
    if not results_dir.exists():
        raise ValueError(f"No results directory found at {results_dir}")

    # Get all method directories
    method_dirs = [
        d for d in results_dir.iterdir() if d.is_dir() and not d.name.startswith("run_")
    ]

    if not method_dirs:
        print(f"No method directories found in {results_dir}")
        print(
            f"Available directories: {[d.name for d in results_dir.iterdir() if d.is_dir()]}"
        )
        raise ValueError("No calibration method directories found")

    # Store results for each method
    all_results = defaultdict(lambda: defaultdict(list))

    # Process each method directory
    for method_dir in method_dirs:
        method_name = method_dir.name
        print(f"\nProcessing {method_name}...")

        # Find all metrics files - try multiple patterns to be safe
        pattern1 = method_dir.glob("metrics_*.json")  # pattern: metrics_1.json
        pattern2 = method_dir.glob("metrics*.json")  # pattern: metrics1.json
        metrics_files = list(pattern1) + list(pattern2)

        if not metrics_files:
            print(f"No metrics files found for {method_name}")
            print(
                f"Available files: {[f.name for f in method_dir.iterdir() if f.is_file()]}"
            )
            continue

        # Load metrics from each split; augment to a common superset of metrics
        for metrics_file in sorted(metrics_files, key=get_split_index):
            split_idx = get_split_index(metrics_file)
            if split_idx is None:
                print(f"Could not determine split index from {metrics_file}")
                continue

            try:
                metrics_raw = load_metrics_from_json(metrics_file)
                metrics = _standardize_metric_names(metrics_raw)
                print(f"Loaded metrics for split {split_idx}")

                # Attempt to augment metrics with the missing family (UM or UC) so all methods share headers
                # Locate associated probs/labels for this split if present
                # Prefer test files; fall back to val if needed
                probs_path = method_dir / f"test_probs_{split_idx}.npy"
                labels_path = method_dir / f"test_labels_{split_idx}.npy"
                if (not probs_path.exists()) or (not labels_path.exists()):
                    probs_path = method_dir / f"val_probs_{split_idx}.npy"
                    labels_path = method_dir / f"val_labels_{split_idx}.npy"
                if probs_path.exists() and labels_path.exists():
                    probs_np = np.load(probs_path)
                    labels_np = np.load(labels_path)
                # If UC keys missing, compute core UC metrics (and opportunistically dcg/w2v)
                uc_keys = {"uc_top_class", "uc_class_wise", "uc_top_k_overall"}
                if not uc_keys.issubset(metrics.keys()):
                    try:
                        uc_metrics = _compute_uc_metrics(probs_np, labels_np)
                        metrics.update(uc_metrics)
                    except Exception as e:
                        print(f"  Warning: UC computation failed for {method_name} split {split_idx}: {e}")

                # Ensure util_dcg is present even if other UC keys were already supplied
                if "uc_dcg" not in metrics:
                    try:
                        from utility_cal.util_dcg import calculate_uc_dcg_distribution

                        _sorted_errs, uc_dcg_worst, _gamma, _vmin, _vmax = calculate_uc_dcg_distribution(
                            jax.random.PRNGKey(0),
                            probs_np,
                            labels_np,
                            use_subsampling=True,
                        )
                        metrics["uc_dcg"] = float(uc_dcg_worst)
                    except Exception as e:
                        print(f"  Warning: DCG UC computation failed for {method_name} split {split_idx}: {e}")

                # Ensure word2vec UC is present for ImageNet-1K (C==1000)
                if int(probs_np.shape[1]) == 1000 and "uc_word2vec" not in metrics:
                    try:
                        from utility_cal.util_word2vec import calculate_uc_word2vec

                        uc_w2v_err, _vmin_w, _vmax_w, _example_vec_u = calculate_uc_word2vec(
                            probs_np,
                            labels_np,
                            use_subsampling=True,
                        )
                        metrics["uc_word2vec"] = float(uc_w2v_err)
                    except Exception as e:
                        print(f"  Warning: Word2Vec UC computation failed for {method_name} split {split_idx}: {e}")
                    # If UM keys missing, compute UM
                    um_keys = {"acc", "brier", "top1_brier", "top1_eq_mass", "top1_eq_width", "cw_brier", "cw_eq_mass", "cw_eq_width", "nll"}
                    if not um_keys.issubset(metrics.keys()):
                        try:
                            um_metrics = _compute_um_metrics(probs_np, labels_np)
                            metrics.update(um_metrics)
                        except Exception as e:
                            print(f"  Warning: UM computation failed for {method_name} split {split_idx}: {e}")

                # Derive max UC between top-k overall and class-wise for this split
                try:
                    if "uc_top_k_overall" in metrics and "uc_class_wise" in metrics:
                        topk_val = float(metrics["uc_top_k_overall"])
                        cw_val = float(metrics["uc_class_wise"])
                        metrics["uc_max_topk_cw"] = float(max(topk_val, cw_val))
                except Exception as e:
                    print(
                        f"  Warning: Failed computing uc_max_topk_cw for {method_name} split {split_idx}: {e}"
                    )

                # Group metrics by their base name (without split index)
                for metric_name, value in metrics.items():
                    # Extract base metric name by removing potential split suffix
                    base_name = metric_name
                    if metric_name.endswith(f"_{split_idx}"):
                        base_name = metric_name[: -len(f"_{split_idx}")]
                    all_results[method_name][base_name].append(value)

            except Exception as e:
                print(f"Error processing {metrics_file}: {str(e)}")
                continue

    # Compute statistics for each method and metric
    final_results = {}
    counts = {}
    for method_name, metrics_dict in all_results.items():
        final_results[method_name] = {}
        counts[method_name] = {}
        for metric_name, values in metrics_dict.items():
            n = len(values)
            counts[method_name][metric_name] = n
            if values:
                mean_val = np.mean(values)
                std_val = np.std(values)
                final_results[method_name][metric_name] = (mean_val, std_val)
            else:
                final_results[method_name][metric_name] = (float("nan"), float("nan"))

    return final_results, counts


def save_results_to_csv(results, output_path):
    """Save results to a CSV file with formatted mean ± std values"""
    # Get all metric names
    all_metrics = set()
    for method_results in results.values():
        all_metrics.update(method_results.keys())

    with open(output_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        # Write header
        writer.writerow(["Method"] + list(sorted(all_metrics)))

        # Write results for each method
        for method_name, metrics in sorted(results.items()):
            row = [method_name]
            for metric in sorted(all_metrics):
                if metric in metrics:
                    mean, std = metrics[metric]
                    row.append(format_result_with_std(mean, std))
                else:
                    row.append("N/A")
            writer.writerow(row)


def save_results_to_csv_sem(results, counts, output_path, multiplier=2.0):
    """Save results to a CSV file with formatted mean ± (multiplier * standard error) values"""
    # Get all metric names
    all_metrics = set()
    for method_results in results.values():
        all_metrics.update(method_results.keys())

    with open(output_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        # Write header
        writer.writerow(["Method"] + list(sorted(all_metrics)))

        # Write results for each method
        for method_name, metrics in sorted(results.items()):
            row = [method_name]
            for metric in sorted(all_metrics):
                if metric in metrics:
                    mean, std = metrics[metric]
                    n = counts.get(method_name, {}).get(metric, 0)
                    row.append(format_result_with_sem(mean, std, n, multiplier=multiplier))
                else:
                    row.append("N/A")
            writer.writerow(row)


def print_results(results):
    """Print results in a formatted table"""
    # Get all metric names
    all_metrics = set()
    for method_results in results.values():
        all_metrics.update(method_results.keys())

    # Print header
    print("\n--- Calibration Results Summary (Mean ± Std) ---")
    print(
        "\nMethod"
        + " " * 15
        + " | "
        + " | ".join(f"{m:15s}" for m in sorted(all_metrics))
    )
    print("-" * (20 + 3 + 18 * len(all_metrics)))

    # Print results for each method
    for method_name, metrics in sorted(results.items()):
        row = [f"{method_name:20s}"]
        for metric in sorted(all_metrics):
            if metric in metrics:
                mean, std = metrics[metric]
                row.append(f"{format_result_with_std(mean, std):15s}")
            else:
                row.append("N/A".ljust(15))
        print(" | ".join(row))


def print_results_sem(results, counts, multiplier=2.0):
    """Print results using mean ± (multiplier * standard error)."""
    # Get all metric names
    all_metrics = set()
    for method_results in results.values():
        all_metrics.update(method_results.keys())

    # Print header
    print(f"\n--- Calibration Results Summary (Mean ± {multiplier:g}*SE) ---")
    print(
        "\nMethod"
        + " " * 15
        + " | "
        + " | ".join(f"{m:15s}" for m in sorted(all_metrics))
    )
    print("-" * (20 + 3 + 18 * len(all_metrics)))

    # Print results for each method
    for method_name, metrics in sorted(results.items()):
        row = [f"{method_name:20s}"]
        for metric in sorted(all_metrics):
            if metric in metrics:
                mean, std = metrics[metric]
                n = counts.get(method_name, {}).get(metric, 0)
                row.append(f"{format_result_with_sem(mean, std, n, multiplier=multiplier):15s}")
            else:
                row.append("N/A".ljust(15))
        print(" | ".join(row))


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate calibration results across splits and generate summary"
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="",
        help="Path to the model directory containing results/ (default: ",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output CSV file path (default: model_dir/calibration_summary.csv)",
    )
    args = parser.parse_args()

    # Set default output path if not provided
    if args.output is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = str(Path(args.model_dir) / f"calibration_summary_{timestamp}.csv")

    print(f"Evaluating calibration results in: {args.model_dir}")
    print(f"Output will be saved to: {args.output}")

    try:
        # Evaluate results
        results, counts = evaluate_calibration_results(args.model_dir)

        # Print results (Mean ± Std)
        print_results(results)

        # Print results (Mean ± 2*SE)
        print_results_sem(results, counts, multiplier=2.0)

        # Save to CSV (Mean ± Std)
        save_results_to_csv(results, args.output)
        print(f"\nResults saved to: {args.output}")

        # Save to CSV (Mean ± 2*SE)
        if args.output.lower().endswith(".csv"):
            sem_output = args.output[:-4] + "_sem2.csv"
        else:
            sem_output = args.output + "_sem2.csv"
        save_results_to_csv_sem(results, counts, sem_output, multiplier=2.0)
        print(f"Results (2*SE) saved to: {sem_output}")

    except Exception as e:
        print(f"Error during evaluation: {str(e)}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
