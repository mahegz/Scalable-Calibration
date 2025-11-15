# util_rank.py

import jax
import jax.numpy as jnp
from jax import jit, vmap
from functools import partial
from tqdm import tqdm
from .helper import (
    _labels_to_one_hot_jax,
    _estimate_uc_error_interval_safe,
    _subsample_data,
    _average_results,
    _combine_ecdf_results,
)


@partial(jit, static_argnames=["n_classes"])
def _get_rank_based_util_arrays(
    probabilities, true_labels_one_hot, theta_vector, n_classes: int
):
    n_samples = probabilities.shape[0]
    true_class_indices = jnp.argmax(true_labels_one_hot, axis=1)
    ranks_for_samples_0idx = jnp.argsort(jnp.argsort(-probabilities, axis=1), axis=1)
    realized_utility_array = theta_vector[
        ranks_for_samples_0idx[jnp.arange(n_samples), true_class_indices]
    ]
    vectorized_u_array = theta_vector[ranks_for_samples_0idx]
    return realized_utility_array, vectorized_u_array


@partial(jit, static_argnames=["n_classes"])
def _get_top_class_util_arrays(probabilities, true_labels_one_hot, n_classes: int):
    n_samples = probabilities.shape[0]
    pred_top_class_indices = jnp.argmax(probabilities, axis=1)
    realized_utility_array = true_labels_one_hot[
        jnp.arange(n_samples), pred_top_class_indices
    ]
    vectorized_u_array = jax.nn.one_hot(
        pred_top_class_indices, n_classes, dtype=probabilities.dtype
    )
    return realized_utility_array, vectorized_u_array


@partial(jit, static_argnames=["n_classes"])
def _get_top_k_util_arrays(
    probabilities, true_labels_one_hot, k_val: int, n_classes: int
):
    n_samples = probabilities.shape[0]
    true_class_indices = jnp.argmax(true_labels_one_hot, axis=1)
    ranks_for_samples_0idx = jnp.argsort(jnp.argsort(-probabilities, axis=1), axis=1)
    vectorized_u_array = (ranks_for_samples_0idx < k_val).astype(probabilities.dtype)
    realized_utility_array = vectorized_u_array[
        jnp.arange(n_samples), true_class_indices
    ]
    return realized_utility_array, vectorized_u_array



#Rank based sampling for eCDF analaysis. 
@partial(jit, static_argnames=["num_utility_samples", "n_classes", "n_samples_data"])
def _rank_based_uc_dist_core(
    key,
    probabilities,
    true_labels_one_hot,
    num_utility_samples: int,
    n_classes: int,
    n_samples_data: int,
):
    raw_thetas_batch = jax.random.uniform(
        key, shape=(num_utility_samples, n_classes), minval=-1.0, maxval=1.0
    )
    # Normalize to unit l_infinity norm before enforcing monotonicity
    theta_max = jnp.max(jnp.abs(raw_thetas_batch), axis=1, keepdims=True)
    raw_thetas_batch = jnp.where(theta_max > 0, raw_thetas_batch / theta_max, raw_thetas_batch)
    theta_vectors_ordered_batch = -jnp.sort(-raw_thetas_batch, axis=1)

    def process_single_theta_vector(theta_vec_ordered):
        realized_u, vectorized_u = _get_rank_based_util_arrays(
            probabilities, true_labels_one_hot, theta_vec_ordered, n_classes
        )
        error, _, _ = _estimate_uc_error_interval_safe(
            probabilities, realized_u, vectorized_u, n_samples_data
        )
        return error

    uc_errors_all_samples = jax.vmap(process_single_theta_vector)(
        theta_vectors_ordered_batch
    )
    overall_max_error = jnp.max(uc_errors_all_samples)
    idx_worst_theta = jnp.argmax(uc_errors_all_samples)
    worst_theta_vector_overall = theta_vectors_ordered_batch[idx_worst_theta]
    realized_u_worst, vectorized_u_worst = _get_rank_based_util_arrays(
        probabilities, true_labels_one_hot, worst_theta_vector_overall, n_classes
    )
    _, worst_interval_min, worst_interval_max = _estimate_uc_error_interval_safe(
        probabilities, realized_u_worst, vectorized_u_worst, n_samples_data
    )
    return (
        jnp.sort(uc_errors_all_samples),
        overall_max_error,
        worst_theta_vector_overall,
        worst_interval_min,
        worst_interval_max,
    )


@partial(jit, static_argnames=["n_classes", "n_samples_data"])
def _top_class_uc_core(
    probabilities, true_labels_one_hot, n_classes: int, n_samples_data: int
):
    realized_u, vectorized_u = _get_top_class_util_arrays(
        probabilities, true_labels_one_hot, n_classes
    )
    error, v_min, v_max = _estimate_uc_error_interval_safe(
        probabilities, realized_u, vectorized_u, n_samples_data
    )
    example_vectorized_u = (
        vectorized_u[0]
        if n_samples_data > 0
        else jnp.zeros(n_classes, dtype=vectorized_u.dtype)
    )
    return error, v_min, v_max, example_vectorized_u


@partial(jit, static_argnames=["n_classes"])
def _compute_ranks(probabilities, n_classes: int):
    """Helper to compute 0-indexed ranks."""
    return jnp.argsort(jnp.argsort(-probabilities, axis=1), axis=1)


@partial(jit, static_argnames=["n_classes", "n_samples_data"])
def _calculate_uc_metrics_for_k_kernel(
    k_val,
    ranks_for_samples_0idx,
    probabilities_jnp,
    true_class_indices_jnp,
    n_classes: int,
    n_samples_data: int,
):
    """Calculates UC error for a single k_val, designed for vmap."""
    vectorized_u_array = (ranks_for_samples_0idx < k_val).astype(
        probabilities_jnp.dtype
    )
    realized_utility_array = vectorized_u_array[
        jnp.arange(n_samples_data), true_class_indices_jnp
    ]
    error, v_min, v_max = _estimate_uc_error_interval_safe(
        probabilities_jnp, realized_utility_array, vectorized_u_array, n_samples_data
    )
    example_vectorized_u = (
        vectorized_u_array[0]
        if n_samples_data > 0
        else jnp.zeros(n_classes, dtype=vectorized_u_array.dtype)
    )
    return error, v_min, v_max, example_vectorized_u


# --- User-facing API ---


def calculate_uc_rank_based_distribution(
    key,
    probabilities_np,
    true_labels_indices_np,
    num_utility_samples=100,
    utility_batch_size=50,
    use_subsampling=True,
    data_subsample_trigger_size=30000,
    data_subsample_max_samples=1000,
    data_num_subsamples=5,
    data_subsampling_seed=42,
):
    n_samples_total, n_classes = probabilities_np.shape

    if n_classes == 0:
        return (jnp.array([]), 0.0, jnp.zeros(0), 0.0, 0.0)
    if n_samples_total == 0:
        return (jnp.array([]), 0.0, jnp.zeros(n_classes), 0.0, 0.0)

    num_utility_batches = (
        num_utility_samples + utility_batch_size - 1
    ) // utility_batch_size
    master_key = key
    all_results_across_utility_batches = []

    for i_util_batch in tqdm(
        range(num_utility_batches), desc="Utility Batches (Rank-Based)"
    ):
        current_utility_samples_in_batch = min(
            utility_batch_size, num_utility_samples - i_util_batch * utility_batch_size
        )
        if current_utility_samples_in_batch <= 0:
            continue

        master_key, util_batch_key = jax.random.split(master_key)
        should_subsample_data = (
            use_subsampling and n_samples_total > data_subsample_trigger_size
        )
        results_for_current_utility_batch = []

        if should_subsample_data:
            data_subsample_list = _subsample_data(
                probabilities_np,
                true_labels_indices_np,
                max_samples=data_subsample_max_samples,
                num_subsamples=data_num_subsamples,
                seed=data_subsampling_seed + i_util_batch,
            )
            data_subsample_keys = jax.random.split(
                util_batch_key, len(data_subsample_list)
            )
            for i_data_sub, (probs_sub, labels_sub) in enumerate(data_subsample_list):
                n_samples_data_sub, _ = probs_sub.shape
                if n_samples_data_sub == 0:
                    continue
                true_labels_one_hot_jnp_sub = _labels_to_one_hot_jax(
                    jnp.asarray(labels_sub), n_classes
                )
                sub_result = _rank_based_uc_dist_core(
                    data_subsample_keys[i_data_sub],
                    jnp.asarray(probs_sub),
                    true_labels_one_hot_jnp_sub,
                    current_utility_samples_in_batch,
                    n_classes,
                    n_samples_data_sub,
                )
                results_for_current_utility_batch.append(sub_result)
        else:
            true_labels_one_hot_jnp = _labels_to_one_hot_jax(
                jnp.asarray(true_labels_indices_np), n_classes
            )
            full_data_result = _rank_based_uc_dist_core(
                util_batch_key,
                jnp.asarray(probabilities_np),
                true_labels_one_hot_jnp,
                current_utility_samples_in_batch,
                n_classes,
                n_samples_total,
            )
            results_for_current_utility_batch.append(full_data_result)

        if results_for_current_utility_batch:
            combined_for_utility_batch = _combine_ecdf_results(
                results_for_current_utility_batch, n_classes
            )
            all_results_across_utility_batches.append(combined_for_utility_batch)

    if not all_results_across_utility_batches:
        return (jnp.array([]), 0.0, jnp.zeros(n_classes), 0.0, 0.0)

    return _combine_ecdf_results(all_results_across_utility_batches, n_classes)


def calculate_uc_top_class(
    probabilities_np,
    true_labels_indices_np,
    use_subsampling=True,
    max_samples=1000,
    num_subsamples=5,
    seed=42,
):
    def _calculate_for_data(probs, labels):
        n_samples_data, n_classes = probs.shape
        true_labels_one_hot_jnp = _labels_to_one_hot_jax(jnp.asarray(labels), n_classes)
        return _top_class_uc_core(
            jnp.asarray(probs), true_labels_one_hot_jnp, n_classes, n_samples_data
        )

    if use_subsampling:
        subsamples = _subsample_data(
            probabilities_np, true_labels_indices_np, max_samples, num_subsamples, seed
        )
        results = [_calculate_for_data(p, l) for p, l in subsamples]
        return _average_results(results)
    else:
        return _calculate_for_data(probabilities_np, true_labels_indices_np)


def calculate_uc_top_k_overall(
    probabilities_np,
    true_labels_indices_np,
    use_subsampling=True,
    max_samples=1000,
    num_subsamples=5,
    seed=42,
):
    def _calculate_for_data(probs, labels):
        n_samples_data, n_classes = probs.shape
        if n_classes == 0:
            return 0.0, 0, 0.0, 0.0, jnp.array([])

        probabilities_jnp = jnp.asarray(probs)
        true_labels_one_hot_jnp = _labels_to_one_hot_jax(jnp.asarray(labels), n_classes)
        true_class_indices_jnp = jnp.argmax(true_labels_one_hot_jnp, axis=1)

        ranks_for_samples_0idx = _compute_ranks(probabilities_jnp, n_classes)
        k_values_jnp = jnp.arange(1, n_classes + 1)

        vmapped_kernel = vmap(
            _calculate_uc_metrics_for_k_kernel,
            in_axes=(0, None, None, None, None, None),
            out_axes=0,
        )
        all_errors, all_vmins, all_vmaxs, all_example_vec_u = vmapped_kernel(
            k_values_jnp,
            ranks_for_samples_0idx,
            probabilities_jnp,
            true_class_indices_jnp,
            n_classes,
            n_samples_data,
        )

        if all_errors.shape[0] == 0:
            return 0.0, 0, 0.0, 0.0, jnp.array([])

        max_error = jnp.max(all_errors)
        argmax_k_idx = jnp.argmax(all_errors)
        return (
            max_error,
            k_values_jnp[argmax_k_idx],
            all_vmins[argmax_k_idx],
            all_vmaxs[argmax_k_idx],
            all_example_vec_u[argmax_k_idx],
        )

    if use_subsampling:
        subsamples = _subsample_data(
            probabilities_np, true_labels_indices_np, max_samples, num_subsamples, seed
        )
        results = [_calculate_for_data(p, l) for p, l in subsamples]
        return _average_results(results)
    else:
        return _calculate_for_data(probabilities_np, true_labels_indices_np)


# --- New: Witness finders to support patching outside the calibrator ---

@partial(jit, static_argnames=["num_utility_samples", "n_classes", "n_samples_data"]) 
def find_worst_rank_sampled_witness(
    key,
    probabilities,
    true_labels_one_hot,
    num_utility_samples: int,
    n_classes: int,
    n_samples_data: int,
):
    """Return (worst_theta_vector, vmin, vmax, vec_u_iter) for sampled rank utilities."""
    (
        _sorted_errors,
        _overall_max_error,
        worst_theta_vector,
        vmin,
        vmax,
    ) = _rank_based_uc_dist_core(
        key,
        probabilities,
        true_labels_one_hot,
        num_utility_samples,
        n_classes,
        n_samples_data,
    )
    _, vec_u_iter = _get_rank_based_util_arrays(
        probabilities, true_labels_one_hot, worst_theta_vector, n_classes
    )
    return worst_theta_vector, vmin, vmax, vec_u_iter


@partial(jit, static_argnames=["n_classes"]) 
def find_worst_linear_sampled_witness(
    key,
    probabilities,
    true_labels_one_hot,
    num_utility_samples: int,
    n_classes: int,
    n_samples_data: int,
):
    """Redirect to util_linear implementation for linear utilities."""
    from .util_linear import find_worst_linear_sampled_witness as _lin_witness
    return _lin_witness(
        key,
        probabilities,
        true_labels_one_hot,
        num_utility_samples,
        n_classes,
        n_samples_data,
    )


@partial(jit, static_argnames=["n_classes"]) 
def find_worst_topk_witness(probabilities, true_labels_one_hot, n_classes: int):
    """Return (k_best, vmin, vmax, vec_u_iter) for Top-K utilities (search over k)."""
    n_samples_data = probabilities.shape[0]
    ranks_for_samples_0idx = _compute_ranks(probabilities, n_classes)
    true_class_indices_jnp = jnp.argmax(true_labels_one_hot, axis=1)
    k_values_jnp = jnp.arange(1, n_classes + 1)

    def per_k(k_val):
        vectorized_u_array = (ranks_for_samples_0idx < k_val).astype(probabilities.dtype)
        realized_utility_array = vectorized_u_array[
            jnp.arange(n_samples_data), true_class_indices_jnp
        ]
        error, vmin, vmax = _estimate_uc_error_interval_safe(
            probabilities, realized_utility_array, vectorized_u_array, n_samples_data
        )
        return error, vmin, vmax

    all_errors, all_vmins, all_vmaxs = jax.vmap(per_k)(k_values_jnp)
    idx_best = jnp.argmax(all_errors)
    k_best = k_values_jnp[idx_best]
    vmin = all_vmins[idx_best]
    vmax = all_vmaxs[idx_best]
    vec_u_iter = (ranks_for_samples_0idx < k_best).astype(probabilities.dtype)
    return k_best, vmin, vmax, vec_u_iter


 
