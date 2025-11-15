# helper.py

import jax
import jax.numpy as jnp
from jax import jit
from functools import partial

import numpy as np


def generate_synthetic_data_numpy(
    n_samples, n_classes, dirichlet_concentration_true, noise_scale_logits
):
    """
    Generates synthetic logits and labels using NumPy.
    Math:
        - True underlying probabilities p_true ~ Dirichlet(alpha)
        - True labels Y_i ~ Categorical(p_true_i) for each sample i
        - Base logits_base = log(p_true)
        - Model logits_model = logits_base + GaussianNoise
    """
    if np.isscalar(dirichlet_concentration_true):
        alpha_params = np.ones(n_classes) * dirichlet_concentration_true + 1e-7
    else:
        alpha_params = np.array(dirichlet_concentration_true) + 1e-7
        if len(alpha_params) != n_classes:
            raise ValueError(
                "dirichlet_concentration_true must be a scalar or match n_classes"
            )
    p_true_underlying = np.random.dirichlet(alpha_params, n_samples)
    true_labels_indices = np.array(
        [np.random.choice(n_classes, p=p_i) for p_i in p_true_underlying]
    )
    base_logits_for_model = np.log(p_true_underlying + 1e-9)
    noise = np.random.normal(
        loc=0, scale=noise_scale_logits, size=base_logits_for_model.shape
    )
    model_logits = base_logits_for_model + noise
    return model_logits, true_labels_indices


# --- JAX Helper Function ---
@partial(jit, static_argnames=["n_classes"])
def _labels_to_one_hot_jax(labels_indices, n_classes: int):
    """
    Converts 1D integer labels to one-hot encoding using JAX.
    Input: labels_indices (shape [n_samples,]), n_classes (int)
    Output: one_hot_labels (shape [n_samples, n_classes])
    Math: Y_one_hot[i, j] = 1 if labels_indices[i] == j, else 0.
    """
    return jax.nn.one_hot(labels_indices, n_classes)


# --- Core UC Error Estimation (Kadane over sorted v_u) ---
@jit
def _estimate_uc_error_interval(
    probabilities, realized_utility_array, vectorized_u_array
):
    """Compute worst-interval UC error using Kadane on A_terms sorted by v_u.

    error = sup_I | (1/n) * sum_i A_i * 1{v_u_i in I} |
    where A_i = realized_utility - v_u, v_u = <f, vec_u>.
    """
    n_samples = probabilities.shape[0]
    v_u_values = jnp.sum(probabilities * vectorized_u_array, axis=1)
    A_terms = realized_utility_array - v_u_values

    # sort by v_u for interval contiguity in v_u-space
    sorted_indices = jnp.argsort(v_u_values)
    sorted_A_terms = A_terms[sorted_indices]
    sorted_v_u_values = v_u_values[sorted_indices]

    # Kadane for max absolute contiguous sum
    dtype = sorted_A_terms.dtype
    n = sorted_A_terms.shape[0]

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

    best_pos_sum, a_pos, b_pos = kadane_max(sorted_A_terms)
    best_neg_sum_pos, a_neg, b_neg = kadane_max(-sorted_A_terms)
    min_sum = -best_neg_sum_pos

    use_pos = jnp.abs(best_pos_sum) >= jnp.abs(min_sum)
    best_sum = jnp.where(use_pos, best_pos_sum, min_sum)
    best_start = jnp.where(use_pos, a_pos, a_neg)
    best_end = jnp.where(use_pos, b_pos, b_neg)

    # Guard empty
    best_sum = jnp.where(n > 0, best_sum, jnp.asarray(0.0, dtype))
    best_start = jnp.where(n > 0, best_start, jnp.asarray(0, jnp.int32))
    best_end = jnp.where(n > 0, best_end, jnp.asarray(0, jnp.int32))

    error = jnp.abs(best_sum) / jnp.maximum(1, n_samples)
    worst_interval_v_u_min = jax.lax.cond(
        n > 0,
        lambda _: sorted_v_u_values[best_start],
        lambda _: jnp.asarray(0.0, sorted_v_u_values.dtype),
        operand=None,
    )
    worst_interval_v_u_max = jax.lax.cond(
        n > 0,
        lambda _: sorted_v_u_values[best_end],
        lambda _: jnp.asarray(0.0, sorted_v_u_values.dtype),
        operand=None,
    )
    return error, worst_interval_v_u_min, worst_interval_v_u_max




#TODO this is shall be removed, in particular we should not have a safe an unsafe verion
@partial(jit, static_argnames=["n_samples_data"])
def _estimate_uc_error_interval_safe(
    probabilities, realized_utility_array, vectorized_u_array, n_samples_data: int
):
    """A wrapper to handle the case of zero samples safely (JAX-friendly)."""
    def _zeros(_):
        z = jnp.asarray(0.0, dtype=probabilities.dtype)
        return z, z, z

    def _compute(_):
        return _estimate_uc_error_interval(
            probabilities, realized_utility_array, vectorized_u_array
        )

    return jax.lax.cond(n_samples_data == 0, _zeros, _compute, operand=None)


# --- Data Sampling and Results stiching ---
def _subsample_data(
    probabilities_np,
    true_labels_indices_np,
    max_samples=1000,
    num_subsamples=5,
    seed=42,
):
    """
    Helper function to subsample data for large datasets.
    Returns a list of subsampled (probabilities, labels) tuples.
    """
    n_samples = probabilities_np.shape[0]
    if n_samples <= max_samples:
        return [(probabilities_np, true_labels_indices_np)]

    rng = np.random.RandomState(seed)
    subsamples = []
    for _ in range(num_subsamples):
        indices = rng.choice(n_samples, size=max_samples, replace=False)
        subsamples.append((probabilities_np[indices], true_labels_indices_np[indices]))
    return subsamples


def _average_results(results_list):
    """Helper function to average results from subsamples for single-value metrics."""
    if not results_list:
        return (0.0,) * 5  # Return a default tuple if list is empty
    if len(results_list) == 1:
        return results_list[0]
    # Average the main error value
    avg_error = np.mean([r[0] for r in results_list])
    # For other return values, take the ones from the subsample with the highest error
    max_error_idx = np.argmax([r[0] for r in results_list])
    return (avg_error,) + results_list[max_error_idx][1:]


def _combine_ecdf_results(results_list, n_classes_for_default_param):
    """
    Combines results from ECDF distribution calculations over subsamples/batches.
    """
    if not results_list:
        return (
            jnp.array([]),
            0.0,
            jnp.zeros(n_classes_for_default_param),
            0.0,
            0.0,
        )

    if len(results_list) == 1:
        return results_list[0]

    all_errors_dist_list = [
        r[0]
        for r in results_list
        if r is not None and r[0] is not None and r[0].size > 0
    ]
    all_errors_dist_sorted = (
        jnp.sort(jnp.concatenate(all_errors_dist_list))
        if all_errors_dist_list
        else jnp.array([])
    )

    overall_max_error = -jnp.inf
    best_result_tuple = None
    for r_tuple in results_list:
        if r_tuple is not None:
            current_max_err = r_tuple[1]
            if current_max_err > overall_max_error:
                overall_max_error = current_max_err
                best_result_tuple = r_tuple
            elif best_result_tuple is None:
                best_result_tuple = r_tuple

    if best_result_tuple is None:
        return (
            all_errors_dist_sorted,
            0.0,
            jnp.zeros(n_classes_for_default_param),
            0.0,
            0.0,
        )

    return (
        all_errors_dist_sorted,
        overall_max_error,
        best_result_tuple[2],
        best_result_tuple[3],
        best_result_tuple[4],
    )


@jit
def project_to_simplex_jax(v):
    """Projects a vector onto the probability simplex using JAX."""
    n_features = v.shape[0]
    u = jnp.sort(v)[::-1]
    cssv = jnp.cumsum(u) - 1.0
    ind = jnp.arange(n_features) + 1
    cond = u - cssv / ind > 0
    true_indices = jnp.where(cond, ind, 0)
    rho = jnp.maximum(jnp.max(true_indices), 1)
    lambda_ = cssv[rho - 1] / rho
    return jnp.maximum(v - lambda_, 0)


