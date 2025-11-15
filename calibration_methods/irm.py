import torch
from sklearn.isotonic import IsotonicRegression
import numpy as np  # Ensure numpy is imported


class IRM:

    def __init__(self):
        """
        Initialize class

        Params:
            temp (float): starting temperature, default 1
            maxiter (int): maximum iterations done by optimizer, however 8 iterations have been maximum.
        """
        self.ir = None  # Initialize self.ir

    # Find the temperature
    def fit(self, logits, labels):
        target_device = "cuda" if torch.cuda.is_available() else "cpu"

        if not isinstance(logits, torch.Tensor):
            logits = torch.from_numpy(logits).double()
        logits_on_target = logits.to(target_device).double()

        if not isinstance(labels, torch.Tensor):
            labels = torch.from_numpy(labels).long()
        labels_on_target = labels.to(target_device)

        softmaxes_on_target = torch.nn.Softmax(dim=1)(logits_on_target)

        labels_onehot_on_target = torch.zeros_like(
            softmaxes_on_target, dtype=torch.double, device=target_device
        )
        labels_onehot_on_target.scatter_(
            1, labels_on_target.long().view(len(labels_on_target), 1), 1
        )

        self.ir = IsotonicRegression(out_of_bounds="clip")

        # IsotonicRegression expects 1D NumPy arrays on CPU
        softmaxes_cpu_flat = softmaxes_on_target.cpu().numpy().flatten()
        labels_onehot_cpu_flat = labels_onehot_on_target.cpu().numpy().flatten()

        self.ir.fit(
            softmaxes_cpu_flat, labels_onehot_cpu_flat
        )  # Use fit, not fit_transform
        return self  # Return self for chaining

    def predict_proba(self, logits):
        """
        Returns:
            calibrated probabilities (nd.array with shape [samples, classes])
        """
        if self.ir is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")

        target_device = "cuda" if torch.cuda.is_available() else "cpu"

        if not isinstance(logits, torch.Tensor):
            logits = torch.from_numpy(logits).double()
        logits_on_target = logits.to(target_device).double()

        softmaxes_on_target = torch.nn.Softmax(dim=1)(logits_on_target)
        original_shape = softmaxes_on_target.shape

        # IsotonicRegression.predict expects 1D NumPy array on CPU
        softmaxes_cpu_flat = softmaxes_on_target.cpu().numpy().flatten()
        predicted_numpy_flat = self.ir.predict(softmaxes_cpu_flat)

        # Reshape and convert back to tensor on target_device for consistent addition
        output_tensor_cpu = (
            torch.from_numpy(predicted_numpy_flat)
            .reshape(original_shape)
            .to(dtype=softmaxes_on_target.dtype)
        )
        output_on_target = output_tensor_cpu.to(target_device)

        final_output = (
            output_on_target + 1e-9 * softmaxes_on_target
        )  # Add small epsilon from original softmax
        return final_output.cpu()  # Return on CPU
