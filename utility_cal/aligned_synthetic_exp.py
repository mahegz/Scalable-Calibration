"""
Run aligned vs. misaligned gain-utility patching on CIFAR100 and ImageNet.

Outputs per-iteration Brier score arrays for each utility class and dataset.

Defaults use the same logits paths as in test_post_hoc.py.
"""

import os
import sys
import argparse
import json
import numpy as np

try:
    from .post_hoc_calibrator import IterativeUtilityCalibrator
    from .test_post_hoc import _load_pt_logits_labels, _split_cal_test
except ImportError:
    _here = os.path.dirname(os.path.abspath(__file__))
    _project_root = os.path.abspath(os.path.join(_here, ".."))
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)
    from utility_cal.post_hoc_calibrator import IterativeUtilityCalibrator
    from utility_cal.test_post_hoc import _load_pt_logits_labels, _split_cal_test


def _run_gain_mode(
    mode_name: str,
    cal_logits: np.ndarray,
    cal_labels: np.ndarray,
    test_logits: np.ndarray,
    n_classes: int,
    max_iters: int,
    stepsize_type: str,
    n_samples_update_iter: int,
):
    calibrator = IterativeUtilityCalibrator(
        utility_class_type=mode_name,
        max_iters=max_iters,
        n_classes=n_classes,
        inputs_are_probabilities=False,
        verbose=False,
        print_every_iters=10,
        n_samples_update_iter=n_samples_update_iter,
        stepsize_type=stepsize_type,
        ls_init_step=0.5,
        ls_backtrack_beta=0.7,
        ls_max_iters=100,
        use_nonmonotone_armijo=False,
    )
    _ = calibrator.fit(cal_logits, cal_labels, test_logits)
    return calibrator


def main():
    parser = argparse.ArgumentParser(description="Aligned vs Misaligned Gain Utilities Brier Histories")
    parser.add_argument("--max-iters", type=int, default=125)
    parser.add_argument("--stepsize-type", type=str, default="line_search", choices=["fixed", "dynamic_alpha", "line_search"]) 
    parser.add_argument("--cifar-base", type=str, default="/)
    parser.add_argument("--imagenet-base", type=str, default="")
    parser.add_argument("--cifar-val-ratio", type=float, default=0.7)
    parser.add_argument("--imagenet-val-ratio", type=float, default=0.5)
    parser.add_argument("--subsample", type=int, default=5000, help="n_samples_update_iter per iteration (use full cal if <=0)")
    parser.add_argument("--outdir", type=str, default=os.path.join(os.path.dirname(__file__), "results"))
    parser.add_argument("--aligned-offdiag-max", type=float, default=0.1)
    parser.add_argument("--misaligned-specialist-weight", type=float, default=0.2)
    args = parser.parse_args()

    # Resolve per-iteration subsample size
    def _resolve_subsample(n_cal: int) -> int:
        return n_cal if args.subsample <= 0 else min(n_cal, max(1, args.subsample))

    # --- CIFAR100 ---
    try:
        cifar_logits, cifar_labels = _load_pt_logits_labels(args.cifar_base, "cifar100")
        n_classes_cifar = int(cifar_logits.shape[1])
        cal_logits_c, cal_labels_c, test_logits_c, test_labels_c = _split_cal_test(
            cifar_logits, cifar_labels, val_ratio=args.cifar_val_ratio, seed=0
        )
        nsi_c = _resolve_subsample(cal_logits_c.shape[0])

        calibrator_aligned_cifar = _run_gain_mode(
            "gain_aligned_sampling",
            cal_logits_c,
            cal_labels_c,
            test_logits_c,
            n_classes_cifar,
            args.max_iters,
            args.stepsize_type,
            nsi_c,
        )
        calibrator_misaligned_cifar = _run_gain_mode(
            "gain_misaligned_sampling",
            cal_logits_c,
            cal_labels_c,
            test_logits_c,
            n_classes_cifar,
            args.max_iters,
            args.stepsize_type,
            nsi_c,
        )

        print("\n=== CIFAR100 ===")
        print(f"Aligned UC History: {np.array(calibrator_aligned_cifar._uc_hist).tolist()}")
        print(f"Misaligned UC History: {np.array(calibrator_misaligned_cifar._uc_hist).tolist()}")

        # Save logs
        os.makedirs(args.outdir, exist_ok=True)
        with open(os.path.join(args.outdir, "cifar100_aligned_uc_history.json"), "w") as f:
            json.dump({"uc_history": calibrator_aligned_cifar._uc_hist}, f)
        with open(os.path.join(args.outdir, "cifar100_misaligned_uc_history.json"), "w") as f:
            json.dump({"uc_history": calibrator_misaligned_cifar._uc_hist}, f)
        # Distribution snapshots every 40 iters
        with open(os.path.join(args.outdir, "cifar100_aligned_uc_snapshots.json"), "w") as f:
            json.dump([
                {"iter": s["iter"], "errors": np.asarray(s["errors"]).astype(float).tolist()}
                for s in getattr(calibrator_aligned_cifar, "_uc_dist_snapshots", [])
            ], f)
        with open(os.path.join(args.outdir, "cifar100_misaligned_uc_snapshots.json"), "w") as f:
            json.dump([
                {"iter": s["iter"], "errors": np.asarray(s["errors"]).astype(float).tolist()}
                for s in getattr(calibrator_misaligned_cifar, "_uc_dist_snapshots", [])
            ], f)
    except Exception as e:
        print(f"CIFAR100 run failed/skipped: {e}")

    # --- ImageNet-1K ---
    try:
        in_logits, in_labels = _load_pt_logits_labels(args.imagenet_base, "imagenet")
        n_classes_in = int(in_logits.shape[1])
        cal_logits_i, cal_labels_i, test_logits_i, test_labels_i = _split_cal_test(
            in_logits, in_labels, val_ratio=args.imagenet_val_ratio, seed=1
        )
        nsi_i = _resolve_subsample(cal_logits_i.shape[0])

        calibrator_aligned_in = _run_gain_mode(
            "gain_aligned_sampling",
            cal_logits_i,
            cal_labels_i,
            test_logits_i,
            n_classes_in,
            args.max_iters,
            args.stepsize_type,
            nsi_i,
        )
        calibrator_misaligned_in = _run_gain_mode(
            "gain_misaligned_sampling",
            cal_logits_i,
            cal_labels_i,
            test_logits_i,
            n_classes_in,
            args.max_iters,
            args.stepsize_type,
            nsi_i,
        )

        print("\n=== ImageNet-1K ===")
        print(f"Aligned UC History: {np.array(calibrator_aligned_in._uc_hist).tolist()}")
        print(f"Misaligned UC History: {np.array(calibrator_misaligned_in._uc_hist).tolist()}")

        # Save logs
        os.makedirs(args.outdir, exist_ok=True)
        with open(os.path.join(args.outdir, "imagenet_aligned_uc_history.json"), "w") as f:
            json.dump({"uc_history": calibrator_aligned_in._uc_hist}, f)
        with open(os.path.join(args.outdir, "imagenet_misaligned_uc_history.json"), "w") as f:
            json.dump({"uc_history": calibrator_misaligned_in._uc_hist}, f)
        with open(os.path.join(args.outdir, "imagenet_aligned_uc_snapshots.json"), "w") as f:
            json.dump([
                {"iter": s["iter"], "errors": np.asarray(s["errors"]).astype(float).tolist()}
                for s in getattr(calibrator_aligned_in, "_uc_dist_snapshots", [])
            ], f)
        with open(os.path.join(args.outdir, "imagenet_misaligned_uc_snapshots.json"), "w") as f:
            json.dump([
                {"iter": s["iter"], "errors": np.asarray(s["errors"]).astype(float).tolist()}
                for s in getattr(calibrator_misaligned_in, "_uc_dist_snapshots", [])
            ], f)
    except Exception as e:
        print(f"ImageNet run failed/skipped: {e}")


if __name__ == "__main__":
    main()


