import jax
import jax.numpy as jnp
from jax import jit, vmap
from functools import partial

from .helper import _estimate_uc_error_interval_safe


@partial(jit, static_argnames=["n_classes"]) 
def generate_aligned_gain_matrix(key, n_classes: int, low_error_tolerance: float = 0.1):
    """Single aligned gain matrix with diag=1 and small off-diagonals in [0, tau]."""
    key, subkey = jax.random.split(key)
    off = jax.random.uniform(subkey, shape=(n_classes, n_classes)) * low_error_tolerance
    eye = jnp.eye(n_classes, dtype=off.dtype)
    gain = off * (1.0 - eye) + eye
    return gain


@partial(jit, static_argnames=["n_classes", "n_subsets"]) 
def generate_misaligned_gain_matrix(key, n_classes: int, n_subsets: int):
    """Single misaligned gain matrix: specialists over a random subset; diag=1, subset off-diags=0.2."""
    key, subset_key, specialist_key = jax.random.split(key, 3)
    assignments = jax.random.randint(subset_key, shape=(n_classes,), minval=0, maxval=n_subsets)
    specialist_subset_idx = jax.random.randint(specialist_key, shape=(), minval=0, maxval=n_subsets)
    is_specialist_class = assignments == specialist_subset_idx
    specialist_row = jnp.where(is_specialist_class, 0.2, 0.0)
    gain = jnp.tile(specialist_row, (n_classes, 1))
    gain = gain.at[jnp.diag_indices(n_classes)].set(1.0)
    return gain


@jit
def get_utility_from_gain_matrix(probabilities, true_labels_one_hot, gain_matrix):
    """Return (realized_utility_array, vectorized_u_array) for a gain matrix R.

    vectorized_u_array[i] = R[i, j*(p)] for j*(p) = argmax_j sum_i p_i R_{ij}
    realized_utility_array = R[true, j*(p)]
    """
    expected_gains = probabilities @ gain_matrix
    best_action_indices = jnp.argmax(expected_gains, axis=1)
    true_class_indices = jnp.argmax(true_labels_one_hot, axis=1)
    realized_utility = gain_matrix[true_class_indices, best_action_indices]
    vectorized_u = gain_matrix[:, best_action_indices]
    return realized_utility, vectorized_u.T


@partial(jit, static_argnames=["n_classes", "n_samples_data"]) 
def _gain_uc_error_core(probabilities, true_labels_one_hot, gain_matrix, n_classes: int, n_samples_data: int):
    realized_u, vectorized_u = get_utility_from_gain_matrix(probabilities, true_labels_one_hot, gain_matrix)
    return _estimate_uc_error_interval_safe(probabilities, realized_u, vectorized_u, n_samples_data)


@partial(jit, static_argnames=["num_gain_samples", "n_classes", "n_samples_data", "low_error_tolerance"]) 
def find_worst_gain_aligned_sampled_witness(
    key,
    probabilities,
    true_labels_one_hot,
    num_gain_samples: int,
    n_classes: int,
    n_samples_data: int,
    low_error_tolerance: float = 0.1,
):
    """Return (worst_gain_matrix, vmin, vmax, vec_u_iter) for aligned gain utilities sampled i.i.d."""
    key, subkey = jax.random.split(key)
    base = jax.random.uniform(subkey, shape=(num_gain_samples, n_classes, n_classes)) * low_error_tolerance
    eye = jnp.eye(n_classes, dtype=base.dtype)
    eye_b = jnp.broadcast_to(eye, (num_gain_samples, n_classes, n_classes))
    gains = base * (1.0 - eye_b) + eye_b

    def per_gain(G):
        return _gain_uc_error_core(probabilities, true_labels_one_hot, G, n_classes, n_samples_data)

    errors, vmins, vmaxs = vmap(per_gain)(gains)
    idx = jnp.argmax(errors)
    worst_gain = gains[idx]
    vmin = vmins[idx]
    vmax = vmaxs[idx]
    _, vec_u_iter = get_utility_from_gain_matrix(probabilities, true_labels_one_hot, worst_gain)
    return worst_gain, vmin, vmax, vec_u_iter, errors


@partial(jit, static_argnames=["num_gain_samples", "n_classes", "n_samples_data", "n_subsets", "specialist_weight"]) 
def find_worst_gain_misaligned_sampled_witness(
    key,
    probabilities,
    true_labels_one_hot,
    num_gain_samples: int,
    n_classes: int,
    n_samples_data: int,
    n_subsets: int = 5,
    specialist_weight: float = 0.2,
):
    """Return (worst_gain_matrix, vmin, vmax, vec_u_iter) for misaligned gain utilities sampled i.i.d."""
    # Sample assignments and specialist per sample
    key_assign, key_spec = jax.random.split(key)
    assignments = jax.random.randint(key_assign, shape=(num_gain_samples, n_classes), minval=0, maxval=n_subsets)
    specialist_subset_idx = jax.random.randint(key_spec, shape=(num_gain_samples,), minval=0, maxval=n_subsets)
    # mask per sample over classes
    is_specialist = assignments == specialist_subset_idx[:, None]
    specialist_row = jnp.where(is_specialist, jnp.asarray(specialist_weight, gains.dtype), 0.0)  # (B, C)
    gains = jnp.broadcast_to(specialist_row[:, None, :], (num_gain_samples, n_classes, n_classes))
    eye = jnp.eye(n_classes, dtype=gains.dtype)
    eye_b = jnp.broadcast_to(eye, gains.shape)
    gains = gains * (1.0 - eye_b) + eye_b

    def per_gain(G):
        return _gain_uc_error_core(probabilities, true_labels_one_hot, G, n_classes, n_samples_data)

    errors, vmins, vmaxs = vmap(per_gain)(gains)
    idx = jnp.argmax(errors)
    worst_gain = gains[idx]
    vmin = vmins[idx]
    vmax = vmaxs[idx]
    _, vec_u_iter = get_utility_from_gain_matrix(probabilities, true_labels_one_hot, worst_gain)
    return worst_gain, vmin, vmax, vec_u_iter, errors


