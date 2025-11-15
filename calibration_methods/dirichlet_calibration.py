import numpy as np
from sklearn.model_selection import train_test_split, ShuffleSplit
from sklearn.metrics import log_loss, brier_score_loss
from scipy.special import softmax
from skopt import BayesSearchCV
from skopt.space import Real
import torch

from calibration_methods.linear_calibrator import LinearCalibrator


# Define a custom scorer for negative log loss that works with our classifier
def neg_log_loss_scorer(estimator, X, y):
    try:
        probs = estimator.predict_proba(X)  # predict_proba now returns CPU tensor
        # Ensure output is probabilities - this check might be redundant if predict_proba is robust
        # and not strictly needed if log_loss handles non-normalized inputs by softmaxing internally,
        # but better to be explicit.
        # However, LinearCalibrator.predict_proba already applies softmax.
        # So, we can directly use probs if they are numpy, or convert if they are tensors.
        if isinstance(
            probs, torch.Tensor
        ):  # Should be CPU tensor from LinearCalibrator
            probs = probs.numpy()

        # Determine the full set of class labels from the estimator
        # LinearCalibrator has a classes_ property that returns np.arange(num_classes)
        estimator_classes = estimator.classes_
        if estimator_classes is None:
            # Fallback if classes_ is not available, infer from probs, but this is less robust
            estimator_classes = np.arange(probs.shape[1])
            print(
                "Warning: Estimator classes_ not found, inferring from probs.shape[1] in neg_log_loss_scorer."
            )

        return -log_loss(y, probs, labels=estimator_classes)
    except Exception as e:
        print(f"Scoring error in neg_log_loss_scorer: {str(e)}")
        return float("-inf")  # Ensure a float is returned on error


def brier_score_scorer(estimator, X, y):
    try:
        probs = estimator.predict_proba(X)  # predict_proba now returns CPU tensor
        if isinstance(
            probs, torch.Tensor
        ):  # Should be CPU tensor from LinearCalibrator
            probs = probs.numpy()

        # Convert y to one-hot if it's not already, assuming y contains class indices
        if y.ndim == 1 or y.shape[1] == 1:
            y_one_hot = np.zeros_like(probs)
            y_one_hot[np.arange(len(y)), y.astype(int)] = 1
        else:
            y_one_hot = y

        return -brier_score_loss(
            y_one_hot.ravel(), probs.ravel()
        )  # Negative Brier score because BayesSearchCV maximizes
    except Exception as e:
        print(f"Scoring error (Brier): {str(e)}")
        return float("-inf")


def DirichletODIR(num_classes, fit_batch_size=128, predict_batch_size=128):
    # Use a single validation split instead of cross-validation
    calibrator = LinearCalibrator(
        use_logits=True,
        odir=True,
        fit_batch_size=fit_batch_size,
        predict_batch_size=predict_batch_size,
    )

    # Define parameter space for Bayesian optimization
    param_space = {
        "reg_lambda": Real(1e-4, 1e3, prior="log-uniform"),
        "reg_mu": Real(1e-4, 1e3, prior="log-uniform"),
    }

    # Use ShuffleSplit for a single validation split
    single_split_cv = ShuffleSplit(n_splits=1, test_size=0.25, random_state=42)

    opt = BayesSearchCV(
        calibrator,
        param_space,
        cv=single_split_cv,  # Use single split
        n_iter=20,
        scoring=neg_log_loss_scorer,
        refit=True,
        verbose=1,
        n_jobs=1,  # Changed from 4 to 1
        random_state=42,
    )
    return opt


def DirichletL2(num_classes, fit_batch_size=128, predict_batch_size=128):
    # Use a single validation split instead of cross-validation
    calibrator = LinearCalibrator(
        use_logits=True,
        odir=False,
        fit_batch_size=fit_batch_size,
        predict_batch_size=predict_batch_size,
    )

    # Define parameter space for Bayesian optimization
    param_space = {
        "reg_lambda": Real(1e-4, 1e3, prior="log-uniform"),
        "reg_mu": Real(1e-4, 1e3, prior="log-uniform"),
    }

    # Use ShuffleSplit for a single validation split
    single_split_cv = ShuffleSplit(n_splits=1, test_size=0.25, random_state=42)

    opt = BayesSearchCV(
        calibrator,
        param_space,
        cv=single_split_cv,
        n_iter=10,
        scoring=neg_log_loss_scorer,
        verbose=1,
        n_jobs=1,  # Changed from 4 to 1
        random_state=42,
    )
    return opt
