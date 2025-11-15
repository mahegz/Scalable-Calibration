import jax
import jax.numpy as jnp
from jax import jit, vmap
from functools import partial

from .helper import (
    _labels_to_one_hot_jax,
    _estimate_uc_error_interval_safe,
    _subsample_data,
    _average_results,
    _combine_ecdf_results,
)
from .util_rank import _compute_ranks


@partial(jit, static_argnames=["n_classes"]) 
def _theta_dcg_gamma(gamma: float, n_classes: int):
    """Return DCG discount vector theta for ranks 1..C mapped to indices 0..C-1.

    theta[r0] = (log2(1 + (r0+1)))^{-gamma} = (log2(2 + r0))^{-gamma}
    Values lie in (0,1], satisfying the [-1,1] bound requirement.
    """
    # ranks 1..C → using zero-index positions 0..C-1
    r = jnp.arange(n_classes) + 1
    # log2(1+r)
    denom = jnp.log2(1.0 + r)
    theta = jnp.power(denom, -gamma)
    return theta


@partial(jit, static_argnames=["n_classes"]) 
def _get_dcg_util_arrays(probabilities, true_labels_one_hot, gamma: float, n_classes: int):
    """Compute realized utility and vectorized utility arrays for DCG(γ).

    realized_utility_array[j] = theta_{rank(p, j)} where theta depends on γ
    vectorized_u_array[i] = theta_{rank position of class i}
    """
    n_samples = probabilities.shape[0]
    theta = _theta_dcg_gamma(gamma, n_classes)
    # ranks 0..C-1
    ranks_for_samples_0idx = _compute_ranks(probabilities, n_classes)
    vectorized_u_array = theta[ranks_for_samples_0idx]
    true_class_indices = jnp.argmax(true_labels_one_hot, axis=1)
    realized_utility_array = vectorized_u_array[jnp.arange(n_samples), true_class_indices]
    return realized_utility_array, vectorized_u_array


@partial(jit, static_argnames=["n_classes", "n_samples_data"]) 
def _dcg_uc_dist_core(
    key,
    probabilities,
    true_labels_one_hot,
    n_classes: int,
    n_samples_data: int,
    gamma_list: jnp.ndarray,
):
    """Compute UC errors over a fixed list of γ values; return distribution and worst γ.

    Returns (sorted_errors, overall_max_error, worst_gamma, worst_vmin, worst_vmax)
    """
    gammas = gamma_list

    def process_single_gamma(g):
        realized_u, vectorized_u = _get_dcg_util_arrays(
            probabilities, true_labels_one_hot, g, n_classes
        )
        error, vmin, vmax = _estimate_uc_error_interval_safe(
            probabilities, realized_u, vectorized_u, n_samples_data
        )
        return error, vmin, vmax

    errors, vmins, vmaxs = vmap(process_single_gamma)(gammas)
    overall_max_error = jnp.max(errors)
    idx = jnp.argmax(errors)
    worst_gamma = gammas[idx]
    worst_vmin = vmins[idx]
    worst_vmax = vmaxs[idx]
    return jnp.sort(errors), overall_max_error, worst_gamma, worst_vmin, worst_vmax


def calculate_uc_dcg_distribution(
    key,
    probabilities_np,
    true_labels_indices_np,
    num_gamma_samples=100,  # ignored; kept for backward compat
    utility_batch_size=50,  # ignored; fixed-grid batching still used
    use_subsampling=True,
    data_subsample_trigger_size=30000,
    data_subsample_max_samples=1000,
    data_num_subsamples=5,
    data_subsampling_seed=42,
    gamma_low=0.5,  # ignored when using fixed grid
    gamma_high=2.0, # ignored when using fixed grid
    fixed_gamma_list: jnp.ndarray = None,
):
    """Compute eCDF-like DCG UC error distribution by sampling γ in [low, high]."""
    n_samples_total, n_classes = probabilities_np.shape

    if n_classes == 0:
        return (jnp.array([]), 0.0, 0.0, 0.0, 0.0)
    if n_samples_total == 0:
        return (jnp.array([]), 0.0, 0.0, 0.0, 0.0)

    # Build fixed γ grid (literature-friendly defaults) if not provided
    if fixed_gamma_list is None:
        fixed_gamma_list = jnp.array([0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
    num_gamma = int(fixed_gamma_list.shape[0])
    num_batches = (num_gamma + utility_batch_size - 1) // utility_batch_size
    master_key = key
    all_results = []

    for i_b in range(num_batches):
        current = min(utility_batch_size, num_gamma - i_b * utility_batch_size)
        if current <= 0:
            continue
        master_key, batch_key = jax.random.split(master_key)
        should_subsample = use_subsampling and n_samples_total > data_subsample_trigger_size
        batch_results = []
        # slice current gamma window
        start = i_b * utility_batch_size
        end = start + current
        gamma_window = fixed_gamma_list[start:end]

        if should_subsample:
            subs = _subsample_data(
                probabilities_np,
                true_labels_indices_np,
                max_samples=data_subsample_max_samples,
                num_subsamples=data_num_subsamples,
                seed=data_subsampling_seed + i_b,
            )
            subkeys = jax.random.split(batch_key, len(subs))
            for (probs_sub, labels_sub), subkey in zip(subs, subkeys):
                n_sub, _ = probs_sub.shape
                if n_sub == 0:
                    continue
                thot = _labels_to_one_hot_jax(jnp.asarray(labels_sub), n_classes)
                result = _dcg_uc_dist_core(
                    subkey,
                    jnp.asarray(probs_sub),
                    thot,
                    n_classes,
                    n_sub,
                    gamma_window,
                )
                batch_results.append(result)
        else:
            thot_full = _labels_to_one_hot_jax(jnp.asarray(true_labels_indices_np), n_classes)
            result = _dcg_uc_dist_core(
                batch_key,
                jnp.asarray(probabilities_np),
                thot_full,
                n_classes,
                n_samples_total,
                gamma_window,
            )
            batch_results.append(result)

        if batch_results:
            combined = _combine_ecdf_results(batch_results, n_classes)
            all_results.append(combined)

    if not all_results:
        return (jnp.array([]), 0.0, 0.0, 0.0, 0.0)

    return _combine_ecdf_results(all_results, n_classes)


def calculate_uc_dcg(
    probabilities_np,
    true_labels_indices_np,
    gamma: float,
    use_subsampling=True,
    max_samples=1000,
    num_subsamples=5,
    seed=42,
):
    """Compute UC error for a fixed DCG(γ) utility."""
    def _calc_for_data(probs, labels):
        n, C = probs.shape
        thot = _labels_to_one_hot_jax(jnp.asarray(labels), C)
        r_u, v_u = _get_dcg_util_arrays(jnp.asarray(probs), thot, gamma, C)
        err, vmin, vmax = _estimate_uc_error_interval_safe(
            jnp.asarray(probs), r_u, v_u, n
        )
        # example vectorized u for reference
        example_vec_u = v_u[0] if n > 0 else jnp.zeros(C, dtype=jnp.asarray(probs).dtype)
        return err, vmin, vmax, example_vec_u

    if use_subsampling:
        subs = _subsample_data(
            probabilities_np, true_labels_indices_np, max_samples, num_subsamples, seed
        )
        results = [_calc_for_data(p, l) for p, l in subs]
        return _average_results(results)
    else:
        return _calc_for_data(probabilities_np, true_labels_indices_np)


@partial(jit, static_argnames=["n_classes", "n_samples_data"]) 
def find_worst_dcg_sampled_witness(
    key,
    probabilities,
    true_labels_one_hot,
    num_gamma_samples: int,  # ignored; kept for signature consistency
    n_classes: int,
    n_samples_data: int,
    gamma_low: float = 0.5,  # ignored
    gamma_high: float = 2.0, # ignored
):
    """Return (worst_gamma, vmin, vmax, vec_u_iter) for sampled DCG utilities."""
    gamma_list = jnp.array([0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
    (_sorted_errors_g, _overall_max_error_g, worst_gamma, vmin, vmax) = _dcg_uc_dist_core(
        key,
        probabilities,
        true_labels_one_hot,
        n_classes,
        n_samples_data,
        gamma_list,
    )
    _, vec_u_iter = _get_dcg_util_arrays(probabilities, true_labels_one_hot, worst_gamma, n_classes)
    return worst_gamma, vmin, vmax, vec_u_iter


