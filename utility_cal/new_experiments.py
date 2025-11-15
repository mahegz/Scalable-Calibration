import jax
import jax.numpy as jnp
import numpy as np
from functools import partial
import os
import glob
from tqdm import tqdm
from scipy.special import softmax as softmax_np
import torch
from .util_gain import (
    generate_aligned_gain_matrix,
    generate_misaligned_gain_matrix,
    get_utility_from_gain_matrix,
    _estimate_uc_error_single_gain_matrix,
)

# --- Evaluation Loop ---


def run_evaluation(
    probabilities,
    labels,
    n_classes,
    gain_matrices,  # Changed from n_utility_samples and utility_type
):
    """
    Evaluates the UC error over a pre-sampled, fixed set of gain matrices.
    """
    uc_errors = []
    true_labels_one_hot = jax.nn.one_hot(jnp.asarray(labels), n_classes)

    # Define a function to process one matrix
    def process_matrix(gain_matrix):
        return _estimate_uc_error_single_gain_matrix(
            probabilities, true_labels_one_hot, gain_matrix
        )

    # Use vmap to efficiently process all gain matrices in the fixed set
    uc_errors = jax.vmap(process_matrix)(gain_matrices)

    return uc_errors


# --- Main Execution ---


def load_data(logits_dir, model_name, dataset_name):
    """
    Loads logits and labels for a given model and dataset.
    """
    path = os.path.join(logits_dir, f"{model_name}_{dataset_name}")
    logits_path = os.path.join(path, f"{dataset_name.lower()}_logits.pt")
    labels_path = os.path.join(path, f"{dataset_name.lower()}_labels.pt")

    logits_tensor = torch.load(logits_path)
    labels_tensor = torch.load(labels_path)

    logits = logits_tensor.numpy()
    labels = labels_tensor.numpy()

    return logits, labels


if __name__ == "__main__":
    # --- Configuration ---
    LOGITS_DIR = "logits"
    MODEL_NAME = "ResNet20_CIFAR100"  # Example, can be changed
    DATASET_NAME = "CIFAR100"
    N_GAIN_MATRICES = 40  # The size of our fixed utility class
    RANDOM_SEED = 42

    # --- Data Loading ---
    print(f"Loading data for {MODEL_NAME} on {DATASET_NAME}...")
    try:
        logits, labels = load_data(LOGITS_DIR, MODEL_NAME, DATASET_NAME)
        n_classes = logits.shape[1]
        probabilities = jax.nn.softmax(jnp.asarray(logits), axis=1)
        print(f"Loaded {probabilities.shape[0]} samples with {n_classes} classes.")
    except FileNotFoundError as e:
        print(f"Error: Data not found for {MODEL_NAME} on {DATASET_NAME}.")
        # Construct the paths again for more helpful debug printing
        path = os.path.join(LOGITS_DIR, f"{MODEL_NAME}_{DATASET_NAME}")
        logits_path = os.path.join(path, f"{DATASET_NAME.lower()}_logits.pt")
        labels_path = os.path.join(path, f"{DATASET_NAME.lower()}_labels.pt")
        print(f"Attempted to load logits from: {os.path.abspath(logits_path)}")
        print(f"Attempted to load labels from: {os.path.abspath(labels_path)}")
        print("Please ensure the files exist in the correct directory.")
        exit()

    key = jax.random.PRNGKey(RANDOM_SEED)

    # --- Pre-sample the fixed set of gain matrices ---
    key, aligned_key, misaligned_key = jax.random.split(key, 3)

    # Generate Aligned Set
    aligned_keys = jax.random.split(aligned_key, N_GAIN_MATRICES)
    aligned_matrices = jax.vmap(
        lambda k: generate_aligned_gain_matrix(k, n_classes=labels.max() + 1)
    )(aligned_keys)

    # Generate Misaligned Set
    misaligned_keys = jax.random.split(misaligned_key, N_GAIN_MATRICES)
    misaligned_matrices = jax.vmap(
        lambda k: generate_misaligned_gain_matrix(
            k, n_classes=labels.max() + 1, n_subsets=5
        )
    )(misaligned_keys)

    # --- Run Aligned Experiment ---
    print(
        f"\nRunning 'aligned' utility experiment on a fixed set of {N_GAIN_MATRICES} matrices..."
    )
    aligned_errors = run_evaluation(
        probabilities, labels, labels.max() + 1, aligned_matrices
    )
    print("--- Aligned Utility Class Results ---")
    print(f"Mean UC Error:   {jnp.mean(aligned_errors):.4f}")
    print(f"Median UC Error: {jnp.median(aligned_errors):.4f}")
    print(f"Max UC Error:    {jnp.max(aligned_errors):.4f}")

    # --- Run Misaligned Experiment ---
    print(
        f"\nRunning 'misaligned' utility experiment on a fixed set of {N_GAIN_MATRICES} matrices..."
    )
    misaligned_errors = run_evaluation(
        probabilities, labels, labels.max() + 1, misaligned_matrices
    )
    print("--- Misaligned Utility Class Results ---")
    print(f"Mean UC Error:   {jnp.mean(misaligned_errors):.4f}")
    print(f"Median UC Error: {jnp.median(misaligned_errors):.4f}")
    print(f"Max UC Error:    {jnp.max(misaligned_errors):.4f}")

    print("\n--- Experiment Finished ---")
