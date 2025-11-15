import torch
from sklearn.isotonic import IsotonicRegression
import numpy as np


class IROvA:

    def __init__(self):
        """
        Initialize class

        Params:
            temp (float): starting temperature, default 1
            maxiter (int): maximum iterations done by optimizer, however 8 iterations have been maximum.
        """
        self.ir = {}

    # Find the temperature
    def fit(self, logits, labels):
        target_device = "cuda" if torch.cuda.is_available() else "cpu"

        # Ensure inputs are tensors and on the target_device
        if not isinstance(logits, torch.Tensor):
            logits = torch.from_numpy(logits).double()
        logits_on_target = logits.to(target_device).double()

        if not isinstance(labels, torch.Tensor):
            labels = torch.from_numpy(labels).long()
        labels_on_target = labels.to(target_device)

        softmaxes_on_target = torch.nn.Softmax(dim=1)(logits_on_target)

        # Create labels_onehot on the same device as softmaxes_on_target
        labels_onehot_on_target = torch.zeros_like(
            softmaxes_on_target, dtype=torch.double, device=target_device
        )
        labels_onehot_on_target.scatter_(
            1, labels_on_target.long().view(len(labels_on_target), 1), 1
        )

        self.ir = {}
        for ii in range(logits_on_target.shape[1]):
            self.ir[ii] = IsotonicRegression(out_of_bounds="clip")
            # IsotonicRegression expects NumPy arrays on CPU
            current_softmax_cpu = softmaxes_on_target[:, ii].cpu().numpy()
            current_labels_onehot_cpu = labels_onehot_on_target[:, ii].cpu().numpy()
            self.ir[ii].fit(current_softmax_cpu, current_labels_onehot_cpu)

        return self

    def predict_proba(self, logits):
        """
        Returns:
            calibrated probabilities (nd.array with shape [samples, classes])
        """
        target_device = "cuda" if torch.cuda.is_available() else "cpu"

        if not isinstance(logits, torch.Tensor):
            logits = torch.from_numpy(logits).double()
        logits_on_target = logits.to(target_device).double()

        softmaxes_on_target = torch.nn.Softmax(dim=1)(logits_on_target)

        calibrated_softmaxes_list = []

        for ii in range(logits_on_target.shape[1]):
            # IsotonicRegression.predict expects NumPy array on CPU
            current_softmax_cpu = softmaxes_on_target[:, ii].cpu().numpy()
            predicted_numpy = self.ir[ii].predict(current_softmax_cpu)
            predicted_tensor_cpu = torch.from_numpy(predicted_numpy).to(
                dtype=softmaxes_on_target.dtype
            )

            # Accumulate on target_device before final .cpu()
            calibrated_column = (
                predicted_tensor_cpu.to(target_device)
                + 1e-9 * softmaxes_on_target[:, ii]
            )
            calibrated_softmaxes_list.append(calibrated_column.unsqueeze(1))

        final_calibrated_softmaxes = torch.cat(calibrated_softmaxes_list, dim=1)
        return final_calibrated_softmaxes.cpu()
