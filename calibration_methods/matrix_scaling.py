import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss, brier_score_loss
from scipy.special import softmax
from skopt import BayesSearchCV
from skopt.space import Real

from calibration_methods.linear_calibrator import LinearCalibrator


# Define a custom scorer for negative log loss that works with our classifier
def neg_log_loss_scorer(estimator, X, y):
    try:
        # LinearCalibrator.predict_proba now returns a CPU torch.Tensor
        probs = estimator.predict_proba(X).numpy()  # Convert to numpy for log_loss
        # Ensure output is probabilities (this check might be redundant if softmax is always applied correctly)
        if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5):
            # If not, apply softmax. This case should ideally not be hit frequently if predict_proba is robust.
            probs = softmax(probs, axis=1)
        return -log_loss(y, probs)
    except Exception as e:
        print(f"Scoring error: {str(e)}")
        return float("-inf")


def brier_score_scorer(estimator, X, y):
    try:
        # LinearCalibrator.predict_proba now returns a CPU torch.Tensor
        probs = estimator.predict_proba(
            X
        ).numpy()  # Convert to numpy for brier_score_loss
        # Ensure output is probabilities (this check might be redundant if softmax is always applied correctly)
        if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5):
            # If not, apply softmax. This case should ideally not be hit frequently if predict_proba is robust.
            probs = softmax(probs, axis=1)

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


def MatrixScaling(fit_batch_size=128, predict_batch_size=1024):
    calibrator = LinearCalibrator(
        use_logits=True,
        reg_lambda=0.0,
        fit_batch_size=fit_batch_size,
        predict_batch_size=predict_batch_size,
    )
    return calibrator


# https://github.com/dirichletcal/experiments_dnn/blob/master/scripts/tune_cal_odir.py
# The commented out lines below correspond to the default parameters. However the grid search for the hyper-parameters is too
# large for experiments in ImageNet. Therefore, we restrict the grid search to be more manageable.


def MatrixScalingODIR(num_classes, fit_batch_size=128, predict_batch_size=1024):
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

    # Use Bayesian optimization with a single validation split
    opt = BayesSearchCV(
        calibrator,
        param_space,
        n_iter=20,  # Total number of iterations
        cv=2,  # Single validation split
        scoring=brier_score_scorer,
        refit=True,
        verbose=1,
        n_jobs=1,  # Changed from 4 to 1
        random_state=42,
    )
    return opt
