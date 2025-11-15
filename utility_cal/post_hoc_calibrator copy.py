# post_hoc_calibrator.py (Corrected)

import jax
import jax.numpy as jnp
from jax import jit, vmap
from functools import partial
import numpy as np
from tqdm import tqdm
from jaxopt import BacktrackingLineSearch

from .helper import _labels_to_one_hot_jax, project_to_simplex_jax
from .util_linear import (
    _get_class_wise_util_arrays,
    _linear_uc_dist_core,
    _get_linear_util_arrays,
    
)
from .util_rank import (
    _compute_ranks,
    _get_top_k_util_arrays,
    _rank_based_uc_dist_core,
    _get_rank_based_util_arrays,
    find_worst_rank_sampled_witness,
    find_worst_topk_witness,
)
from .util_dcg import (
    _get_dcg_util_arrays,
    _dcg_uc_dist_core,
    find_worst_dcg_sampled_witness,
)
from .util_word2vec import (
    build_imagenet_word2vec_similarity_builtin,
    _get_w2v_util_arrays,
)
from .util_linear import find_worst_classwise_witness, find_worst_linear_sampled_witness
from .util_gain import (
    find_worst_gain_aligned_sampled_witness,
    find_worst_gain_misaligned_sampled_witness,
    get_utility_from_gain_matrix,
)
from .metrics import (
    _calculate_brier_score_jax,
    _calculate_accuracy_jax,
    evaluate_all_metrics,
)


@jit
def _brier_after_step(f_current, y_one_hot, direction, step_scalar, n_classes: int):
    f_projected = jax.vmap(project_to_simplex_jax)(f_current + step_scalar * direction)
    return _calculate_brier_score_jax(f_projected, y_one_hot, n_classes)

@jit
def _estimate_uc_error_interval_signed(
    probabilities, vectorized_u_array, true_labels_one_hot
):
    """Compute worst-interval utility calibration statistic and sign.

    Given per-sample probabilities f(X) (shape [n, C]), utility vectors
    vec_u(X) (shape [n, C]), and one-hot labels Y (shape [n, C]), this computes:
      - v_u = <f(X), vec_u(X)>: predicted expected utility (see paper Eq. (vU)).
      - B   = <Y - f(X), vec_u(X)>: utility gap u(f(X), Y) - v_u(X).

    By sorting samples by v_u and scanning all closed intervals I over the sorted
    values, it returns the interval I* that maximizes the empirical utility
    calibration error (see paper Eq. (defUC)). Returns:
      - error_abs:     sup_I | mean[B · 1{v_u ∈ I}] | (worst-case absolute error).
      - signed_expectation: same quantity without absolute value (gives update sign).
      - worst_interval_v_u_min / _max: endpoints of I* in v_u-space.

    Note: O(n^2) in n = number of samples due to all-interval scan; typically
    paired with subsampling in the outer loop for scalability.
    """
    n_samples = probabilities.shape[0]
    vec_Y_minus_f_X = true_labels_one_hot - probabilities
    #(
    B_terms = jnp.sum(vec_Y_minus_f_X * vectorized_u_array, axis=1)
    # values of proxy utility function. 
    v_u_values = jnp.sum(probabilities * vectorized_u_array, axis=1)

    sorted_indices = jnp.argsort(v_u_values)
    sorted_B_terms = B_terms[sorted_indices]
    sorted_v_u_values = v_u_values[sorted_indices]

    # ---------------------------------------------------------------------
    # Original O(n^2) all-interval scan (kept for reference):
    # prefix_sum_B = jnp.concatenate([jnp.array([0.0]), jnp.cumsum(sorted_B_terms)])
    # idx_i, idx_j = jnp.triu_indices(n_samples)
    # sum_B_in_intervals = prefix_sum_B[idx_j + 1] - prefix_sum_B[idx_i]
    # argmax_idx_flat = jnp.argmax(jnp.abs(sum_B_in_intervals))
    # error_abs = jnp.abs(sum_B_in_intervals[argmax_idx_flat]) / n_samples
    # signed_expectation = sum_B_in_intervals[argmax_idx_flat] / n_samples
    # worst_interval_v_u_min = sorted_v_u_values[idx_i[argmax_idx_flat]]
    # worst_interval_v_u_max = sorted_v_u_values[idx_j[argmax_idx_flat]]
    # return error_abs, signed_expectation, worst_interval_v_u_min, worst_interval_v_u_max
    # ---------------------------------------------------------------------

    # Replacement: O(n log n) + O(n) using Kadane over sorted B terms
    # to find the max absolute contiguous sum in s-order (v_u space).
    dtype = sorted_B_terms.dtype
    n = sorted_B_terms.shape[0]

    def kadane_max(arr):
        def body_fun(i, carry):
            curr_sum, best_sum, curr_start, best_start, best_end = carry
            x = arr[i]
            reset = curr_sum <= 0
            new_sum = jnp.where(reset, x, curr_sum + x)
            new_start = jnp.where(reset, i, curr_start)
            better = new_sum > best_sum
            upd_best_sum = jnp.where(better, new_sum, best_sum)
            upd_best_start = jnp.where(better, new_start, best_start)
            upd_best_end = jnp.where(better, i, best_end)
            return (new_sum, upd_best_sum, new_start, upd_best_start, upd_best_end)

        init = (
            jnp.asarray(0.0, dtype),
            jnp.asarray(-jnp.inf, dtype),
            jnp.asarray(0, jnp.int32),
            jnp.asarray(0, jnp.int32),
            jnp.asarray(-1, jnp.int32),
        )
        curr_sum, best_sum, curr_start, best_start, best_end = jax.lax.fori_loop(
            0, n, body_fun, init
        )
        return best_sum, best_start, best_end

    best_pos_sum, a_pos, b_pos = kadane_max(sorted_B_terms)
    best_neg_sum_pos, a_neg, b_neg = kadane_max(-sorted_B_terms)
    min_sum = -best_neg_sum_pos

    use_pos = jnp.abs(best_pos_sum) >= jnp.abs(min_sum)
    best_sum = jnp.where(use_pos, best_pos_sum, min_sum)
    best_start = jnp.where(use_pos, a_pos, a_neg)
    best_end = jnp.where(use_pos, b_pos, b_neg)

    # Guard against empty selections (e.g., n == 0); fall back to zeros.
    best_sum = jnp.where(n > 0, best_sum, jnp.asarray(0.0, dtype))
    best_start = jnp.where(n > 0, best_start, jnp.asarray(0, jnp.int32))
    best_end = jnp.where(n > 0, best_end, jnp.asarray(0, jnp.int32))

    error_abs = jnp.abs(best_sum) / jnp.maximum(1, n_samples)
    signed_expectation = best_sum / jnp.maximum(1, n_samples)
    n_is_pos = n > 0
    worst_interval_v_u_min = jax.lax.cond(
        n_is_pos,
        lambda _: sorted_v_u_values[best_start],
        lambda _: jnp.asarray(0.0, sorted_v_u_values.dtype),
        operand=None,
    )
    worst_interval_v_u_max = jax.lax.cond(
        n_is_pos,
        lambda _: sorted_v_u_values[best_end],
        lambda _: jnp.asarray(0.0, sorted_v_u_values.dtype),
        operand=None,
    )

    return error_abs, signed_expectation, worst_interval_v_u_min, worst_interval_v_u_max

@partial(jit, static_argnames=["n_classes"])
def _worst_interval_and_patch_from_vec_u(
    probabilities,  # (n, C)
    true_labels_one_hot,  # (n, C)
    vectorized_u_array,  # (n, C)
    n_classes: int,
):
    """Return (error_abs, signed_E, I_min, I_max, patch_dir) for given vec_u."""
    err, signed_E, I_min, I_max = _estimate_uc_error_interval_signed(
        probabilities, vectorized_u_array, true_labels_one_hot
    )
    v_u_values = jnp.sum(probabilities * vectorized_u_array, axis=1)
    indicator = jnp.logical_and(v_u_values >= I_min, v_u_values <= I_max)
    patch_dir = vectorized_u_array * indicator[:, jnp.newaxis]
    return err, signed_E, I_min, I_max, patch_dir


@partial(jit, static_argnames=["n_classes"]) 
def _choose_worst_patch_class_wise(
    probabilities, true_labels_one_hot, n_classes: int
):
    """Scan classes, return worst (err, signed_E, I_min, I_max, patch_dir, param)."""
    def process_single_class(c_idx):
        _, vec_u = _get_class_wise_util_arrays(
            probabilities, true_labels_one_hot, c_idx, n_classes
        )
        err, signed_E, I_min, I_max, patch_dir = _worst_interval_and_patch_from_vec_u(
            probabilities, true_labels_one_hot, vec_u, n_classes
        )
        return err, signed_E, I_min, I_max, patch_dir

    errs, signed_Es, I_mins, I_maxs, patch_dirs = vmap(
        process_single_class
    )(jnp.arange(n_classes))

    idx = jnp.argmax(errs)
    return (
        errs[idx],
        signed_Es[idx],
        I_mins[idx],
        I_maxs[idx],
        patch_dirs[idx],
        idx,
    )


@partial(jit, static_argnames=["n_classes"]) 
def _choose_worst_patch_top_k(
    probabilities, true_labels_one_hot, n_classes: int
):
    """Scan K=1..C, return worst (err, signed_E, I_min, I_max, patch_dir, K)."""
    def process_single_k(k_val):
        _, vec_u = _get_top_k_util_arrays(
            probabilities, true_labels_one_hot, k_val, n_classes
        )
        err, signed_E, I_min, I_max, patch_dir = _worst_interval_and_patch_from_vec_u(
            probabilities, true_labels_one_hot, vec_u, n_classes
        )
        return err, signed_E, I_min, I_max, patch_dir

    k_vals = jnp.arange(1, n_classes + 1)
    errs, signed_Es, I_mins, I_maxs, patch_dirs = vmap(process_single_k)(k_vals)
    idx = jnp.argmax(errs)
    return (
        errs[idx],
        signed_Es[idx],
        I_mins[idx],
        I_maxs[idx],
        patch_dirs[idx],
        k_vals[idx],
    )


def find_worst_patch(
    f_current_jax, Y_one_hot_jnp, n_classes: int, utility_class_type: str
):
    results_list = []

    if utility_class_type in ["class_wise", "union_cw_topk"]:
        err, signed_E, I_min, I_max, patch_dir, param = _choose_worst_patch_class_wise(
            f_current_jax, Y_one_hot_jnp, n_classes
        )
        results_list.append((err, signed_E, I_min, I_max, param, "class_wise", patch_dir))

    if utility_class_type in ["top_k", "union_cw_topk"]:
        err, signed_E, I_min, I_max, patch_dir, param = _choose_worst_patch_top_k(
            f_current_jax, Y_one_hot_jnp, n_classes
        )
        results_list.append((err, signed_E, I_min, I_max, param, "top_k", patch_dir))

    if not results_list:
        return -1.0, None

    # In the case union_cw_topk,
    best = max(results_list, key=lambda x: x[0])
    err, signed_E, I_min, I_max, param, util_type, patch_dir = best
    current_best_patch_info = (util_type, int(param), I_min, I_max, signed_E, patch_dir)
    return err, current_best_patch_info



@partial(jit, static_argnames=["n_classes"]) 
def _compute_step_dynamic_alpha(patch_dir, signed_E, n_classes: int):
    """Jitted adaptive step: eta = signed_E / E[||patch_dir||^2] (or n_classes fallback)."""
    denom = jnp.mean(jnp.sum(jnp.square(patch_dir), axis=1))
    denom = jnp.where(denom > 0, denom, jnp.asarray(n_classes, dtype=patch_dir.dtype))
    return signed_E / (denom + 1e-9)


@partial(jit, static_argnames=["n_classes", "max_iters"])
def _compute_step_line_search_brier(
    f_current,
    y_one_hot,
    patch_dir,
    signed_E,
    n_classes: int,
    init_step: float,
    beta: float,
    max_iters: int = 100,
):
    """Jitted backtracking line search for Brier score using jaxopt."""
    direction = jnp.sign(signed_E) * patch_dir

    def fun_with_projection(f_perturbed):
        f_projected = jax.vmap(project_to_simplex_jax)(f_perturbed)
        return _calculate_brier_score_jax(f_projected, y_one_hot, n_classes)

    ls = BacktrackingLineSearch(
        fun=fun_with_projection,
        maxiter=max_iters,
        decrease_factor=beta,
        condition="armijo",
    )
    step_final, state = ls.run(
        init_stepsize=jnp.asarray(init_step, f_current.dtype),
        params=f_current,
        descent_direction=direction,
    )
    step_final = jnp.where(state.failed, 0.0, step_final)
    return step_final, state.failed





@jit
def _apply_patch_full_jitted(probs, vec_u_full, I_min, I_max, eta):
    v_u = jnp.sum(probs * vec_u_full, axis=1)
    mask = jnp.logical_and(v_u >= I_min, v_u <= I_max)
    patch_dir = vec_u_full * mask[:, jnp.newaxis]
    return jax.vmap(project_to_simplex_jax)(probs + eta * patch_dir)






class IterativeUtilityCalibrator:
    """Iterative post-hoc calibrator that reduces utility calibration error."""
    def __init__(self, **kwargs):
        """Initialize the calibrator with utility family and optimization settings.

        Args:
            utility_class_type: One of {'class_wise', 'classwise', 'top_k', 'union_rank', 'union_cw_topk', 'union_sampling', 'union_sampling_linear', 'union_all'}.
            max_iters: Maximum number of update iterations.
            n_classes: Number of classes (required).
            inputs_are_probabilities: If True, inputs are probabilities; else logits.
            verbose: If True, shows progress and periodic metrics.
            print_every_iters: Print frequency when verbose is True.
            n_samples_update_iter: Optional subsample size per iteration.
            update_subsampling_seed_base: Base RNG seed for subsampling.
            stepsize_type: 'fixed' or 'dynamic_alpha' or 'line_search'.
            fixed_stepsize_value: Step size for 'fixed' step size type.
        """
        self.utility_class_type = kwargs.get("utility_class_type", "union_cw_topk")
        self.max_iters = int(kwargs.get("max_iters", 100))
        self.n_classes = int(kwargs["n_classes"])  
        self.inputs_are_probabilities = kwargs.get("inputs_are_probabilities", False)
        self.verbose = kwargs.get("verbose", False)
        self.print_every_iters = kwargs.get("print_every_iters", 10)
        self.n_samples_update_iter = kwargs.get("n_samples_update_iter")
        self.update_subsampling_seed_base = kwargs.get(
            "update_subsampling_seed_base", 0
        )
        self.stepsize_type = kwargs.get("stepsize_type", "fixed")
        self.fixed_stepsize_value = kwargs.get("fixed_stepsize_value", 0.01)
        # Line search params (used when stepsize_type == 'line_search')
        self.ls_init_step = kwargs.get("ls_init_step", 0.5)
        self.ls_backtrack_beta = kwargs.get("ls_backtrack_beta", 0.7)
        self.ls_max_iters = int(kwargs.get("ls_max_iters", 100))
        # Sampling params (used when utility_class_type is sampling-based)
        self.sampled_rank_num_utilities = int(
            kwargs.get("sampled_rank_num_utilities", 512)
        )
        self.sampled_rank_seed_base = int(
            kwargs.get("sampled_rank_seed_base", 12345)
        )
        self.sampled_linear_num_utilities = int(
            kwargs.get("sampled_linear_num_utilities", self.sampled_rank_num_utilities)
        )
        self.sampled_linear_seed_base = int(
            kwargs.get("sampled_linear_seed_base", self.sampled_rank_seed_base + 9999)
        )
        # Line search robustness
        self.ls_min_step = float(kwargs.get("ls_min_step", 1e-3))
        self.ls_fallback_to_dynamic_alpha = bool(
            kwargs.get("ls_fallback_to_dynamic_alpha", True)
        )
        # Nonmonotone Armijo settings
        self.use_nonmonotone_armijo = bool(
            kwargs.get("use_nonmonotone_armijo", True)
        )
        self.nonmonotone_window = int(kwargs.get("nonmonotone_window", 5))
        self._brier_hist = []
        self._uc_hist = []
        self._uc_dist_snapshots = []  # list of dicts: {"iter": t, "errors": np.array([...])}
        self._nm_ref = None
        # DCG parameters
        self.sampled_dcg_num_gammas = int(
            kwargs.get("sampled_dcg_num_gammas", 256)
        )
        self.sampled_dcg_seed_base = int(
            kwargs.get("sampled_dcg_seed_base", 34567)
        )
        self.dcg_gamma_low = float(kwargs.get("dcg_gamma_low", 0.5))
        self.dcg_gamma_high = float(kwargs.get("dcg_gamma_high", 2.0))
        self.dcg_fixed_gamma = kwargs.get("dcg_fixed_gamma", None)

        # Word2Vec parameters
        self.w2v_model_path = kwargs.get("w2v_model_path")
        self.w2v_gensim_model_name = kwargs.get(
            "w2v_gensim_model_name", "word2vec-google-news-300"
        )
        self.w2v_binary = kwargs.get("w2v_binary")
        self.w2v_cache_dir = kwargs.get("w2v_cache_dir")
        self._w2v_S = None

        # Gain-utility parameters (to control UC magnitude while keeping max utility <= 1)
        self.gain_aligned_offdiag_max = float(
            kwargs.get("gain_aligned_offdiag_max", 0.1)
        )
        self.gain_misaligned_specialist_weight = float(
            kwargs.get("gain_misaligned_specialist_weight", 0.2)
        )

        if self.utility_class_type == "classwise":
            self.utility_class_type = "class_wise"
        if self.utility_class_type == "union_rank":
            self.utility_class_type = "top_k"
        # Note: DCG uses fixed gamma grid in util_dcg helpers

    def get_step(self, f_current, y_one_hot, patch_dir, signed_E):
        """Compute step size according to configured strategy.

        - fixed: uses self.fixed_stepsize_value * sign(signed_E)
        - dynamic_alpha: uses jitted _compute_step_dynamic_alpha
        - line_search: backtracking line search on Brier score (jitted helper)
        """
        if self.stepsize_type == "fixed":
            return self.fixed_stepsize_value * jnp.sign(signed_E)
        elif self.stepsize_type == "dynamic_alpha":
            return _compute_step_dynamic_alpha(patch_dir, signed_E, self.n_classes)
        elif self.stepsize_type == "line_search":
            step, failed = _compute_step_line_search_brier(
                f_current,
                y_one_hot,
                patch_dir,
                signed_E,
                self.n_classes,
                self.ls_init_step,
                self.ls_backtrack_beta,
                self.ls_max_iters,
            )
            eta_ls = step * jnp.sign(signed_E)
            if self.ls_fallback_to_dynamic_alpha:
                eta_da = _compute_step_dynamic_alpha(
                    patch_dir, signed_E, self.n_classes
                )
                da_mag = jnp.abs(eta_da)
                use_da = jnp.logical_or(
                    failed,
                    step < da_mag,
                )
                if self.verbose:
                    try:
                        failed_py = bool(failed)
                        step_val = float(step)
                        da_mag_val = float(da_mag)
                    except Exception:
                        failed_py = False
                        step_val = 0.0
                        da_mag_val = 0.0
                    too_small = (step_val < da_mag_val)
                    if failed_py:
                        print(
                            f"  Line search failed; falling back to dynamic_alpha (|LS| vs |DA|: {step_val:.3e} vs {da_mag_val:.3e})."
                        )
                    elif too_small:
                        print(
                            f"  Line search step {step_val:.3e} < |dynamic_alpha| {da_mag_val:.3e}; using dynamic_alpha."
                        )
                    else:
                        print(
                            f"  Line search accepted: step {step_val:.3e} >= |dynamic_alpha| {da_mag_val:.3e}."
                        )
                eta_candidate = jnp.where(use_da, eta_da, eta_ls)
                if self.use_nonmonotone_armijo and self._nm_ref is not None:
                    direction = jnp.sign(signed_E) * patch_dir
                    ref_val = float(self._nm_ref)
                    step_abs = float(jnp.abs(eta_candidate))
                    # Backtrack until nonmonotone condition holds
                    iters = 0
                    while iters < self.ls_max_iters and step_abs > 0.0:
                        brier_new = float(_brier_after_step(
                            f_current, y_one_hot, direction, jnp.asarray(step_abs, f_current.dtype), self.n_classes
                        ))
                        if brier_new <= ref_val + 1e-12:
                            break
                        step_abs *= float(self.ls_backtrack_beta)
                        iters += 1
                    eta_candidate = jnp.asarray(step_abs, f_current.dtype) * jnp.sign(signed_E)
                return eta_candidate
            else:
                step_clamped = jnp.maximum(
                    step, jnp.asarray(self.ls_min_step, step.dtype)
                )
                if self.verbose:
                    try:
                        failed_py = bool(failed)
                        step_val = float(step)
                    except Exception:
                        failed_py = False
                        step_val = 0.0
                    if failed_py:
                        print(
                            f"  Line search failed; clamping step to min_step={self.ls_min_step}."
                        )
                    elif step_val < float(self.ls_min_step):
                        print(
                            f"  Line search step {step_val:.3e} < min_step {float(self.ls_min_step):.3e}; clamping."
                        )
                return step_clamped * jnp.sign(signed_E)
        else:
            raise ValueError(f"Unsupported stepsize_type: {self.stepsize_type}")

    def _apply_patch_full(self, probs, vec_u_full, I_min, I_max, eta):
        """Apply masked update along vec_u_full over [I_min, I_max] with simplex projection.

        Args:
            probs: jnp.ndarray of shape (n, C), current probabilities.
            vec_u_full: jnp.ndarray of shape (n, C), per-sample utility vectors.
            I_min, I_max: scalars defining the worst interval in v_u-space.
            eta: scalar stepsize (can be signed).

        Returns:
            jnp.ndarray of shape (n, C), updated and projected probabilities.
        """
        return _apply_patch_full_jitted(probs, vec_u_full, I_min, I_max, eta)

    def _patch_single_step(self, f_iter, Y_iter_one_hot, vec_u_iter, f_cal_jax, f_test_jax, vec_u_cal, vec_u_test):
        max_err_val, signed_E, I_min, I_max = _estimate_uc_error_interval_signed(
            f_iter, vec_u_iter, Y_iter_one_hot
        )
        if float(max_err_val) < 1e-9:
            return max_err_val, None, f_cal_jax, f_test_jax
        v_u_iter = jnp.sum(f_iter * vec_u_iter, axis=1)
        ind_iter = jnp.logical_and(v_u_iter >= I_min, v_u_iter <= I_max)
        patch_dir_iter = vec_u_iter * ind_iter[:, jnp.newaxis]
        eta = self.get_step(f_iter, Y_iter_one_hot, patch_dir_iter, signed_E)
        f_cal_jax = self._apply_patch_full(f_cal_jax, vec_u_cal, I_min, I_max, eta)
        if f_test_jax.shape[0] > 0:
            f_test_jax = self._apply_patch_full(f_test_jax, vec_u_test, I_min, I_max, eta)
        return max_err_val, eta, f_cal_jax, f_test_jax

    def _vec_u_for_util(self, util_type: str, param_best, vec_param, probs):
        if util_type == "class_wise":
            _, vec = _get_class_wise_util_arrays(
                probs, jnp.zeros_like(probs), int(param_best), self.n_classes
            )
            return vec
        if util_type == "top_k":
            _, vec = _get_top_k_util_arrays(
                probs, jnp.zeros_like(probs), int(param_best), self.n_classes
            )
            return vec
        if util_type == "rank_sampled":
            _, vec = _get_rank_based_util_arrays(
                probs, jnp.zeros_like(probs), vec_param, self.n_classes
            )
            return vec
        if util_type == "linear_sampled":
            _, vec = _get_linear_util_arrays(
                probs, jnp.zeros_like(probs), vec_param, self.n_classes
            )
            return vec
        if util_type == "dcg":
            _, vec = _get_dcg_util_arrays(
                probs, jnp.zeros_like(probs), float(param_best), self.n_classes
            )
            return vec
        if util_type == "w2v":
            _, vec = _get_w2v_util_arrays(probs, jnp.zeros_like(probs), vec_param, self.n_classes)
            return vec
        raise ValueError(f"Unsupported util_type in _vec_u_for_util: {util_type}")

    def fit(
        self, X_cal_np: np.ndarray, Y_cal_labels_np: np.ndarray, X_test_np: np.ndarray
    ):
        """Calibrate test predictions using a calibration set.

        Args:
            X_cal_np: Calibration logits/probabilities, shape (n_cal, n_classes).
            Y_cal_labels_np: Calibration labels, shape (n_cal,).
            X_test_np: Test logits/probabilities, shape (n_test, n_classes).

        Returns:
            Calibrated test probabilities, shape (n_test, n_classes).
        """
        n_cal, n_test = X_cal_np.shape[0], X_test_np.shape[0]
        f_cal_jax = (
            jax.nn.softmax(X_cal_np, axis=1)
            if not self.inputs_are_probabilities
            else jnp.asarray(X_cal_np)
        )
        f_test_jax = (
            jax.nn.softmax(X_test_np, axis=1)
            if not self.inputs_are_probabilities
            else jnp.asarray(X_test_np)
        )

        

        Y_cal_labels_jnp = jnp.asarray(Y_cal_labels_np)
        Y_cal_one_hot_jnp = _labels_to_one_hot_jax(Y_cal_labels_jnp, self.n_classes)



        # Optional: initial metrics (Brier)
        if self.verbose:
            brier0 = _calculate_brier_score_jax(f_cal_jax, Y_cal_one_hot_jnp, self.n_classes)
            print(f"  Iter 0: Cal Brier={float(brier0):.4f}")

        for t in tqdm(
            range(self.max_iters),
            desc=f"Calibrating ({self.utility_class_type})",
            disable=not self.verbose,
        ):
            #subsample part of the job. 
            if self.n_samples_update_iter and 0 < self.n_samples_update_iter < n_cal:
                key_sub = jax.random.PRNGKey(self.update_subsampling_seed_base + t)
                sub_indices = jax.random.choice(
                    key_sub, n_cal, shape=(self.n_samples_update_iter,), replace=False
                )
                f_iter, Y_iter_one_hot, n_iter_samples = (
                    f_cal_jax[sub_indices],
                    Y_cal_one_hot_jnp[sub_indices],
                    self.n_samples_update_iter,
                )
            else:
                f_iter, Y_iter_one_hot, n_iter_samples = (
                    f_cal_jax,
                    Y_cal_one_hot_jnp,
                    n_cal,
                )

            # compute nonmonotone reference on the current iter subset
            brier_iter = _calculate_brier_score_jax(
                f_iter, Y_iter_one_hot, self.n_classes
            )
            self._brier_hist.append(float(brier_iter))
            ref_start = max(0, len(self._brier_hist) - self.nonmonotone_window)
            self._nm_ref = max(self._brier_hist[ref_start:]) if self._brier_hist else None

            if self.utility_class_type == "union_sampling":
                key_rank = jax.random.PRNGKey(self.sampled_rank_seed_base + t)
                worst_theta_vector, I_min, I_max, vec_u_iter = find_worst_rank_sampled_witness(
                    key_rank, f_iter, Y_iter_one_hot, self.sampled_rank_num_utilities, self.n_classes, n_iter_samples
                )
                # Build vec_u on cal/test
                _, vec_u_cal = _get_rank_based_util_arrays(
                    f_cal_jax, jnp.zeros_like(f_cal_jax), worst_theta_vector, self.n_classes
                )
                _, vec_u_test = _get_rank_based_util_arrays(
                    f_test_jax, jnp.zeros_like(f_test_jax), worst_theta_vector, self.n_classes
                )
                max_err_val, eta, f_cal_jax, f_test_jax = self._patch_single_step(
                    f_iter, Y_iter_one_hot, vec_u_iter, f_cal_jax, f_test_jax, vec_u_cal, vec_u_test
                )
                if eta is None:
                    break
            elif self.utility_class_type == "union_sampling_linear":
                key_lin = jax.random.PRNGKey(self.sampled_linear_seed_base + t)
                worst_a_vector, I_min, I_max, vec_u_iter = find_worst_linear_sampled_witness(
                    key_lin, f_iter, Y_iter_one_hot, self.sampled_linear_num_utilities, self.n_classes, n_iter_samples
                )
                _, vec_u_cal = _get_linear_util_arrays(
                    f_cal_jax, jnp.zeros_like(f_cal_jax), worst_a_vector, self.n_classes
                )
                _, vec_u_test = _get_linear_util_arrays(
                    f_test_jax, jnp.zeros_like(f_test_jax), worst_a_vector, self.n_classes
                )
                max_err_val, eta, f_cal_jax, f_test_jax = self._patch_single_step(
                    f_iter, Y_iter_one_hot, vec_u_iter, f_cal_jax, f_test_jax, vec_u_cal, vec_u_test
                )
                self._uc_hist.append(float(max_err_val))
                if eta is None:
                    break
            elif self.utility_class_type == "union_all":
                candidates = []
                # class-wise
                c_best, Imin_cw, Imax_cw, vec_u_cw = find_worst_classwise_witness(f_iter, Y_iter_one_hot, self.n_classes)
                err_cw, sE_cw, _a, _b = _estimate_uc_error_interval_signed(f_iter, vec_u_cw, Y_iter_one_hot)
                candidates.append((err_cw, sE_cw, Imin_cw, Imax_cw, "class_wise", int(c_best), vec_u_cw, None))
                # top-k
                k_best, Imin_tk, Imax_tk, vec_u_tk = find_worst_topk_witness(f_iter, Y_iter_one_hot, self.n_classes)
                err_tk, sE_tk, _c, _d = _estimate_uc_error_interval_signed(f_iter, vec_u_tk, Y_iter_one_hot)
                candidates.append((err_tk, sE_tk, Imin_tk, Imax_tk, "top_k", int(k_best), vec_u_tk, None))
                # rank-sampled
                key_rank = jax.random.PRNGKey(self.sampled_rank_seed_base + t)
                worst_theta_vector, Imin_rank, Imax_rank, vec_u_rank = find_worst_rank_sampled_witness(
                    key_rank, f_iter, Y_iter_one_hot, self.sampled_rank_num_utilities, self.n_classes, n_iter_samples
                )
                err_rank, sE_rank, _e, _f = _estimate_uc_error_interval_signed(f_iter, vec_u_rank, Y_iter_one_hot)
                candidates.append((err_rank, sE_rank, Imin_rank, Imax_rank, "rank_sampled", None, vec_u_rank, worst_theta_vector))
                # linear-sampled
                key_lin = jax.random.PRNGKey(self.sampled_linear_seed_base + t)
                worst_a_vector, Imin_lin, Imax_lin, vec_u_lin = find_worst_linear_sampled_witness(
                    key_lin, f_iter, Y_iter_one_hot, self.sampled_linear_num_utilities, self.n_classes, n_iter_samples
                )
                err_lin, sE_lin, _g, _h = _estimate_uc_error_interval_signed(f_iter, vec_u_lin, Y_iter_one_hot)
                candidates.append((err_lin, sE_lin, Imin_lin, Imax_lin, "linear_sampled", None, vec_u_lin, worst_a_vector))

                # choose and apply
                idx_best = int(jnp.argmax(jnp.array([c[0] for c in candidates])))
                max_err_val, _sE, I_min, I_max, util_type_best, param_best, vec_u_iter, vec_param = candidates[idx_best]
                vec_u_cal = self._vec_u_for_util(util_type_best, param_best, vec_param, f_cal_jax)
                vec_u_test = self._vec_u_for_util(util_type_best, param_best, vec_param, f_test_jax)
                max_err_val, eta, f_cal_jax, f_test_jax = self._patch_single_step(
                    f_iter, Y_iter_one_hot, vec_u_iter, f_cal_jax, f_test_jax, vec_u_cal, vec_u_test
                )
                self._uc_hist.append(float(max_err_val))
                if eta is None:
                    break
            
            
            
            
            elif self.utility_class_type == "dcg_sampling":
                key_dcg = jax.random.PRNGKey(self.sampled_dcg_seed_base + t)
                worst_gamma, I_min, I_max, vec_u_iter = find_worst_dcg_sampled_witness(
                    key_dcg, f_iter, Y_iter_one_hot, self.sampled_dcg_num_gammas, self.n_classes, n_iter_samples, self.dcg_gamma_low, self.dcg_gamma_high
                )
                _, vec_u_cal = _get_dcg_util_arrays(
                    f_cal_jax, jnp.zeros_like(f_cal_jax), worst_gamma, self.n_classes
                )
                _, vec_u_test = _get_dcg_util_arrays(
                    f_test_jax, jnp.zeros_like(f_test_jax), worst_gamma, self.n_classes
                )
                max_err_val, eta, f_cal_jax, f_test_jax = self._patch_single_step(
                    f_iter, Y_iter_one_hot, vec_u_iter, f_cal_jax, f_test_jax, vec_u_cal, vec_u_test
                )
                self._uc_hist.append(float(max_err_val))
                if eta is None:
                    break

            

            elif self.utility_class_type == "w2v":
                # Lazy-build S once
                if self._w2v_S is None:
                    _, S_np = build_imagenet_word2vec_similarity_builtin(
                        w2v_model_path=self.w2v_model_path,
                        gensim_model_name=self.w2v_gensim_model_name,
                        binary=self.w2v_binary,
                        cache_dir=self.w2v_cache_dir,
                    )
                    self._w2v_S = jnp.asarray(S_np)

                # worst interval using fixed S
                _, vec_u_iter = _get_w2v_util_arrays(
                    f_iter, Y_iter_one_hot, self._w2v_S, self.n_classes
                )
                max_err_val, signed_E, I_min, I_max = _estimate_uc_error_interval_signed(
                    f_iter, vec_u_iter, Y_iter_one_hot
                )
                self._uc_hist.append(float(max_err_val))
                if max_err_val < 1e-9:
                    if self.verbose:
                        print(f"  Max error {float(max_err_val):.2e} is below tolerance. Stopping at iter {t}.")
                    break
                v_u_iter = jnp.sum(f_iter * vec_u_iter, axis=1)
                ind_iter = jnp.logical_and(v_u_iter >= I_min, v_u_iter <= I_max)
                patch_dir_iter = vec_u_iter * ind_iter[:, jnp.newaxis]
                eta = self.get_step(f_iter, Y_iter_one_hot, patch_dir_iter, signed_E)

                # apply to full cal/test
                _, vec_u_cal = _get_w2v_util_arrays(
                    f_cal_jax, jnp.zeros_like(f_cal_jax), self._w2v_S, self.n_classes
                )
                v_u_cal = jnp.sum(f_cal_jax * vec_u_cal, axis=1)
                ind_cal = jnp.logical_and(v_u_cal >= I_min, v_u_cal <= I_max)
                patch_dir_cal = vec_u_cal * ind_cal[:, jnp.newaxis]
                f_cal_jax = jax.vmap(project_to_simplex_jax)(f_cal_jax + eta * patch_dir_cal)

                if n_test > 0:
                    _, vec_u_test = _get_w2v_util_arrays(
                        f_test_jax, jnp.zeros_like(f_test_jax), self._w2v_S, self.n_classes
                    )
                    v_u_test = jnp.sum(f_test_jax * vec_u_test, axis=1)
                    ind_test = jnp.logical_and(v_u_test >= I_min, v_u_test <= I_max)
                    patch_dir_test = vec_u_test * ind_test[:, jnp.newaxis]
                    f_test_jax = jax.vmap(project_to_simplex_jax)(f_test_jax + eta * patch_dir_test)

            elif self.utility_class_type == "gain_aligned_sampling":
                key_gain = jax.random.PRNGKey(self.sampled_rank_seed_base + t)
                worst_G, I_min, I_max, vec_u_iter, all_errors = find_worst_gain_aligned_sampled_witness(
                    key_gain, f_iter, Y_iter_one_hot, self.sampled_rank_num_utilities, self.n_classes, n_iter_samples, self.gain_aligned_offdiag_max
                )
                # build vec_u over cal/test
                _, vec_u_cal = get_utility_from_gain_matrix(f_cal_jax, jnp.zeros_like(f_cal_jax), worst_G)
                _, vec_u_test = get_utility_from_gain_matrix(f_test_jax, jnp.zeros_like(f_test_jax), worst_G)
                max_err_val, eta, f_cal_jax, f_test_jax = self._patch_single_step(
                    f_iter, Y_iter_one_hot, vec_u_iter, f_cal_jax, f_test_jax, vec_u_cal, vec_u_test
                )
                self._uc_hist.append(float(max_err_val))
                # snapshot every 40 iterations
                if ((t + 1) % 40) == 0:
                    try:
                        self._uc_dist_snapshots.append({"iter": int(t + 1), "errors": np.array(all_errors)})
                    except Exception:
                        pass
                if eta is None:
                    break

            elif self.utility_class_type == "gain_misaligned_sampling":
                key_gain = jax.random.PRNGKey(self.sampled_rank_seed_base + t)
                worst_G, I_min, I_max, vec_u_iter, all_errors = find_worst_gain_misaligned_sampled_witness(
                    key_gain, f_iter, Y_iter_one_hot, self.sampled_rank_num_utilities, self.n_classes, n_iter_samples, 5, self.gain_misaligned_specialist_weight
                )
                _, vec_u_cal = get_utility_from_gain_matrix(f_cal_jax, jnp.zeros_like(f_cal_jax), worst_G)
                _, vec_u_test = get_utility_from_gain_matrix(f_test_jax, jnp.zeros_like(f_test_jax), worst_G)
                max_err_val, eta, f_cal_jax, f_test_jax = self._patch_single_step(
                    f_iter, Y_iter_one_hot, vec_u_iter, f_cal_jax, f_test_jax, vec_u_cal, vec_u_test
                )
                self._uc_hist.append(float(max_err_val))
                if ((t + 1) % 40) == 0:
                    try:
                        self._uc_dist_snapshots.append({"iter": int(t + 1), "errors": np.array(all_errors)})
                    except Exception:
                        pass
                if eta is None:
                    break

            else:
                max_err_val, worst_patch = find_worst_patch(
                    f_iter, Y_iter_one_hot, self.n_classes, self.utility_class_type
                )

                if max_err_val < 1e-9 or worst_patch is None:
                    if self.verbose:
                        print(
                            f"  Max error {float(max_err_val):.2e} is below tolerance. Stopping at iter {t}."
                        )
                    break

                util_type, param, _Imin, _Imax, _sE, _patch_dir = worst_patch
                param_int = int(param)
                if util_type == "class_wise":
                    _, vec_u_iter = _get_class_wise_util_arrays(
                        f_iter, Y_iter_one_hot, param_int, self.n_classes
                    )
                else:
                    _, vec_u_iter = _get_top_k_util_arrays(
                        f_iter, Y_iter_one_hot, param_int, self.n_classes
                    )

                vec_u_cal = self._vec_u_for_util("class_wise" if util_type == "class_wise" else "top_k", param_int, None, f_cal_jax)
                vec_u_test = self._vec_u_for_util("class_wise" if util_type == "class_wise" else "top_k", param_int, None, f_test_jax)
                max_err_val, eta, f_cal_jax, f_test_jax = self._patch_single_step(
                    f_iter, Y_iter_one_hot, vec_u_iter, f_cal_jax, f_test_jax, vec_u_cal, vec_u_test
                )
                self._uc_hist.append(float(max_err_val))
                if eta is None:
                    break

            if self.verbose and (t + 1) % self.print_every_iters == 0:
                brier = _calculate_brier_score_jax(
                    f_cal_jax, Y_cal_one_hot_jnp, self.n_classes
                )
                print(
                    f"  Iter {t+1}: Cal Brier={float(brier):.4f}, Max Error={float(max_err_val):.4f}, Eta={float(eta):.4g}"
                )

        return np.array(f_test_jax)
