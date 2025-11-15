# metrics.py

import numpy as np
import jax
import jax.numpy as jnp
from functools import partial
from jax import jit

# Import the specific UC calculation functions from our refactored files
from .util_linear import calculate_uc_class_wise
from .util_rank import calculate_uc_top_class, calculate_uc_top_k_overall
from .util_dcg import calculate_uc_dcg_distribution
from .util_word2vec import calculate_uc_word2vec
from .helper import _labels_to_one_hot_jax


# --- JAX-based metrics for internal use ---
@partial(jit, static_argnames=["n_classes"])
def _calculate_brier_score_jax(probs, true_labels_one_hot, n_classes):
    return jnp.mean(jnp.sum(jnp.square(probs - true_labels_one_hot), axis=1))


@jit
def _calculate_accuracy_jax(probs, true_labels_indices):
    return jnp.mean(jnp.argmax(probs, axis=1) == true_labels_indices)


# --- NumPy-based metrics for evaluation ---
def calculate_brier_score_np(probs_np, labels_np, n_classes):
    """Calculates the Brier score using NumPy."""
    one_hot_labels = np.eye(n_classes)[labels_np.astype(int)]
    return np.mean(np.sum(np.square(probs_np - one_hot_labels), axis=1))


def calculate_accuracy_np(probs_np, labels_np):
    """Calculates accuracy using NumPy."""
    return np.mean(np.argmax(probs_np, axis=1) == labels_np)


def evaluate_all_metrics(probs_np, labels_np, n_classes, method_name_for_log=""):
    """Evaluates all metrics for a given set of predictions."""
    if probs_np.shape[0] == 0:
        print(
            f"Warning: Empty predictions for {method_name_for_log}, returning NaN metrics."
        )
        return {
            "accuracy": np.nan,
            "brier_score": np.nan,
            "uc_top_class": np.nan,
            "uc_class_wise": np.nan,
            "uc_top_k_overall": np.nan,
        }

    metrics = {}
    use_subsampling_eval = True  # Or configure as needed

    metrics["accuracy"] = calculate_accuracy_np(probs_np, labels_np)
    metrics["brier_score"] = calculate_brier_score_np(probs_np, labels_np, n_classes)

    uc_tc_err, _, _, _ = calculate_uc_top_class(
        probs_np, labels_np, use_subsampling=use_subsampling_eval
    )
    metrics["uc_top_class"] = float(uc_tc_err)

    uc_cw_err, _, _, _, _ = calculate_uc_class_wise(
        probs_np, labels_np, use_subsampling=use_subsampling_eval
    )
    metrics["uc_class_wise"] = float(uc_cw_err)

    uc_tk_err, _, _, _, _ = calculate_uc_top_k_overall(
        probs_np, labels_np, use_subsampling=use_subsampling_eval
    )
    metrics["uc_top_k_overall"] = float(uc_tk_err)

    # DCG utilities (worst over fixed gamma grid)
    try:
        _sorted_errs, uc_dcg_worst, _gamma, _vmin, _vmax = calculate_uc_dcg_distribution(
            jax.random.PRNGKey(0),
            probs_np,
            labels_np,
            use_subsampling=use_subsampling_eval,
        )
        metrics["uc_dcg"] = float(uc_dcg_worst)
    except Exception:
        metrics["uc_dcg"] = np.nan

    # Word2Vec utilities (only if C == 1000)
    if int(n_classes) == 1000:
        try:
            uc_w2v_err, _vmin_w, _vmax_w, _example_vec_u = calculate_uc_word2vec(
                probs_np,
                labels_np,
                use_subsampling=use_subsampling_eval,
            )
            metrics["uc_word2vec"] = float(uc_w2v_err)
        except Exception:
            metrics["uc_word2vec"] = np.nan

    return metrics
