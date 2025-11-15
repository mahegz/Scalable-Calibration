# util_linear.py

import jax
import jax.numpy as jnp
from jax import jit
from functools import partial
from tqdm import tqdm

from .helper import (
    _labels_to_one_hot_jax,
    _estimate_uc_error_interval_safe,
    _subsample_data,
    _average_results,
    _combine_ecdf_results,
)


#
@partial(jit, static_argnames=["n_classes"])
def _get_linear_util_arrays(
    probabilities, true_labels_one_hot, a_vector, n_classes: int
):
    # get v_array, u_array for a specific drawn vector.
    n_samples = probabilities.shape[0]
    true_class_indices = jnp.argmax(true_labels_one_hot, axis=1)
    realized_utility_array = a_vector[true_class_indices]
    vectorized_u_array = jnp.tile(a_vector, (n_samples, 1))
    return realized_utility_array, vectorized_u_array


@partial(jit, static_argnames=["n_classes"])
def _get_class_wise_util_arrays(
    probabilities, true_labels_one_hot, class_index_c: int, n_classes: int
):
    # get v_array, u_array for a specific drawn vector.
    n_samples = probabilities.shape[0]
    realized_utility_array = true_labels_one_hot[:, class_index_c]
    vectorized_u_array_single = jax.nn.one_hot(
        jnp.array(class_index_c), n_classes, dtype=probabilities.dtype
    )
    vectorized_u_array = jnp.tile(vectorized_u_array_single, (n_samples, 1))
    return realized_utility_array, vectorized_u_array


# --- JITted Core Distribution Calculation Functions ---


@partial(jit, static_argnames=["num_utility_samples", "n_classes", "n_samples_data"])
def _linear_uc_dist_core(
    key,
    probabilities,
    true_labels_one_hot,
    num_utility_samples: int,
    n_classes: int,
    n_samples_data: int,
):
    a_vectors_batch = jax.random.uniform(
        key, shape=(num_utility_samples, n_classes), minval=-1.0, maxval=1.0
    )
    # Normalize each sampled vector to unit l_infinity norm
    a_max = jnp.max(jnp.abs(a_vectors_batch), axis=1, keepdims=True)
    a_vectors_batch = jnp.where(a_max > 0, a_vectors_batch / a_max, a_vectors_batch)

    def process_single_a_vector(a_vec):
        realized_u, vectorized_u = _get_linear_util_arrays(
            probabilities, true_labels_one_hot, a_vec, n_classes
        )
        error, _, _ = _estimate_uc_error_interval_safe(
            probabilities, realized_u, vectorized_u, n_samples_data
        )
        return error

    uc_errors_all_samples = jax.vmap(process_single_a_vector)(a_vectors_batch)
    overall_max_error = jnp.max(uc_errors_all_samples)
    idx_worst_a = jnp.argmax(uc_errors_all_samples)
    worst_a_vector_overall = a_vectors_batch[idx_worst_a]
    realized_u_worst, vectorized_u_worst = _get_linear_util_arrays(
        probabilities, true_labels_one_hot, worst_a_vector_overall, n_classes
    )
    _, worst_interval_min, worst_interval_max = _estimate_uc_error_interval_safe(
        probabilities, realized_u_worst, vectorized_u_worst, n_samples_data
    )
    return (
        jnp.sort(uc_errors_all_samples),
        overall_max_error,
        worst_a_vector_overall,
        worst_interval_min,
        worst_interval_max,
    )


@partial(jit, static_argnames=["n_cls", "n_samp"])
def _class_wise_uc_single_core(
    class_to_calc: int, probs_j, thot_j, n_cls: int, n_samp: int
):
    r_u, v_u = _get_class_wise_util_arrays(probs_j, thot_j, class_to_calc, n_cls)
    err, vmi, vma = _estimate_uc_error_interval_safe(probs_j, r_u, v_u, n_samp)
    param_vec = jax.nn.one_hot(jnp.array(class_to_calc), n_cls, dtype=probs_j.dtype)
    return err, vmi, vma, param_vec


def calculate_uc_linear_distribution(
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
        range(num_utility_batches), desc="Utility Batches (Linear)"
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
                sub_result = _linear_uc_dist_core(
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
            full_data_result = _linear_uc_dist_core(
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


def calculate_uc_class_wise(
    probabilities_np,
    true_labels_indices_np,
    use_subsampling=True,
    max_samples=1000,
    num_subsamples=5,
    seed=42,
):
    def _calculate_for_data(probs, labels):
        n_samples_data, n_classes = probs.shape
        true_labels_jnp = jnp.asarray(labels)
        probabilities_jnp = jnp.asarray(probs)
        true_labels_one_hot_jnp = _labels_to_one_hot_jax(true_labels_jnp, n_classes)

        all_errors, all_vmins, all_vmaxs, all_param_vecs = [], [], [], []
        for c_idx_py in range(n_classes):
            error, v_min, v_max, param_vec = _class_wise_uc_single_core(
                c_idx_py,
                probabilities_jnp,
                true_labels_one_hot_jnp,
                n_classes,
                n_samples_data,
            )
            all_errors.append(error)
            all_vmins.append(v_min)
            all_vmaxs.append(v_max)
            all_param_vecs.append(param_vec)

        all_errors_jnp = jnp.array(all_errors)
        max_error = jnp.max(all_errors_jnp)
        worst_class_idx = jnp.argmax(all_errors_jnp)
        return (
            max_error,
            worst_class_idx,
            all_vmins[worst_class_idx],
            all_vmaxs[worst_class_idx],
            all_param_vecs[worst_class_idx],
        )

    if use_subsampling:
        subsamples = _subsample_data(
            probabilities_np, true_labels_indices_np, max_samples, num_subsamples, seed
        )
        results = [_calculate_for_data(p, l) for p, l in subsamples]
        return _average_results(results)
    else:
        return _calculate_for_data(probabilities_np, true_labels_indices_np)


@partial(jit, static_argnames=["n_classes"]) 
def find_worst_classwise_witness(probabilities, true_labels_one_hot, n_classes: int):
    """Return (c_best, vmin, vmax, vec_u_iter) for class-wise utilities (search over classes)."""
    n_samples_data = probabilities.shape[0]
    c_indices = jnp.arange(n_classes)

    def per_c(c_idx):
        realized = true_labels_one_hot[:, c_idx]
        vec_one = jax.nn.one_hot(jnp.array(c_idx), n_classes, dtype=probabilities.dtype)
        vectorized_u_array = jnp.tile(vec_one, (n_samples_data, 1))
        error, vmin, vmax = _estimate_uc_error_interval_safe(
            probabilities, realized, vectorized_u_array, n_samples_data
        )
        return error, vmin, vmax

    all_errors, all_vmins, all_vmaxs = jax.vmap(per_c)(c_indices)
    idx_best = jnp.argmax(all_errors)
    c_best = c_indices[idx_best]
    vmin = all_vmins[idx_best]
    vmax = all_vmaxs[idx_best]
    vec_one = jax.nn.one_hot(jnp.array(c_best), n_classes, dtype=probabilities.dtype)
    vec_u_iter = jnp.tile(vec_one, (n_samples_data, 1))
    return c_best, vmin, vmax, vec_u_iter


@partial(jit, static_argnames=["num_utility_samples", "n_classes", "n_samples_data"]) 
def find_worst_linear_sampled_witness(
    key,
    probabilities,
    true_labels_one_hot,
    num_utility_samples: int,
    n_classes: int,
    n_samples_data: int,
):
    """Return (worst_a_vector, vmin, vmax, vec_u_iter) for sampled linear utilities."""
    (
        _sorted_errors,
        _overall_max_error,
        worst_a_vector,
        vmin,
        vmax,
    ) = _linear_uc_dist_core(
        key,
        probabilities,
        true_labels_one_hot,
        num_utility_samples,
        n_classes,
        n_samples_data,
    )
    _, vec_u_iter = _get_linear_util_arrays(
        probabilities, true_labels_one_hot, worst_a_vector, n_classes
    )
    return worst_a_vector, vmin, vmax, vec_u_iter
