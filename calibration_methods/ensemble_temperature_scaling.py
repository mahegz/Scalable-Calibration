import torch
import numpy as np
from scipy.optimize import minimize
from calibration_methods.temperature_scaling import TemperatureScaling


class EnsembleTemperatureScaling:

    def __init__(self, loss="mse", predict_batch_size=128):
        """
        Initialize class

        Params:
            loss (str): loss to use for temperature scaling, can be "mse" or "ce".
            predict_batch_size (int): Batch size for inference in predict_proba.
        """
        self.loss = loss
        self.predict_batch_size = predict_batch_size
        self.temp = None  # Will be set in fit
        self.w = None  # Will be set in fit

    def _ce_loss_fun(self, w, p0, p1, p2, labels):
        # Calculates the cross-entropy loss
        p = w[0] * p0 + w[1] * p1 + w[2] * p2
        loss = torch.nn.CrossEntropyLoss()(p, labels)
        return loss

    def _mse_loss_fun(self, w, *args):
        # Calculates the MSE loss
        p0, p1, p2, labels = args
        p = w[0] * p0 + w[1] * p1 + w[2] * p2
        p = torch.nn.functional.normalize(p, p=1)

        # Ensure labels_onehot is created on the same device as p0 (target_device) and with dtype=torch.double
        labels_onehot = torch.zeros_like(p0, dtype=torch.double, device=p0.device)
        labels_onehot.scatter_(1, labels.long().view(len(labels), 1), 1)

        loss = torch.mean(torch.sum((p - labels_onehot) ** 2, dim=1, keepdim=True))
        return loss

    # Find the temperature
    def fit(self, logits, labels, verbose=False):
        """
        Trains the model and finds optimal temperature

        Params:
            logits: the output from neural network for each class (shape [samples, classes])
            true: one-hot-encoding of true labels.

        Returns:
            the results of optimizer after minimizing is finished.
        """
        # Determine target device for internal ops, but scipy parts will use CPU
        target_device = "cuda" if torch.cuda.is_available() else "cpu"

        # For internal TemperatureScaling, its fit method now handles CPU conversion
        logits_for_ts = logits.to(target_device).double()
        labels_for_ts = labels.to(target_device)

        ts_calibrator = TemperatureScaling(loss=self.loss)
        ts_calibrator.fit(logits_for_ts, labels_for_ts)
        self.temp = ts_calibrator.temp  # self.temp is a numpy float

        # Prepare p0, p1, p2 on target_device first for consistency if GPU is used for PyTorch ops
        # These are intermediate probabilities used by the ensemble.
        p0_target = torch.nn.Softmax(dim=1)(logits_for_ts / self.temp)
        p1_target = torch.nn.Softmax(dim=1)(logits_for_ts)
        p2_target = torch.ones_like(logits_for_ts) / logits_for_ts.shape[1]

        # For scipy.optimize.minimize, convert these intermediate probs and labels to CPU
        p0_cpu = p0_target.cpu()
        p1_cpu = p1_target.cpu()
        p2_cpu = p2_target.cpu()
        labels_cpu = labels_for_ts.cpu()

        bnds_w = (
            (0.0, 1.0),
            (0.0, 1.0),
            (0.0, 1.0),
        )

        def my_constraint_fun(x):
            return np.sum(x) - 1

        constraints = {
            "type": "eq",
            "fun": my_constraint_fun,
        }
        if self.loss == "ce":
            opt = minimize(
                self._ce_loss_fun,
                (1.0, 0.0, 0.0),
                args=(p0_cpu, p1_cpu, p2_cpu, labels_cpu),  # Pass CPU tensors
                method="SLSQP",
                constraints=constraints,
                bounds=bnds_w,
                tol=1e-12,
                options={"disp": verbose},
            )
        elif self.loss == "mse":
            opt = minimize(
                self._mse_loss_fun,
                (1.0, 0.0, 0.0),
                args=(p0_cpu, p1_cpu, p2_cpu, labels_cpu),  # Pass CPU tensors
                method="SLSQP",
                constraints=constraints,
                bounds=bnds_w,
                tol=1e-12,
                options={"disp": verbose},
            )
        self.w = opt.x
        if verbose:
            print(f"Temperature: {self.temp:1.2f}" + " Weights = " + str(self.w))

        return opt

    def predict_proba(self, logits, temp=None):
        """
        Scales logits based on the temperature and returns calibrated probabilities

        Params:
            logits: logits values of data (output from neural network) for each class (shape [samples, classes])
            temp: if not set use temperatures find by model or previously set.

        Returns:
            calibrated probabilities (torch.Tensor on CPU with shape [samples, classes])
        """
        if self.temp is None or self.w is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")

        target_device = "cuda" if torch.cuda.is_available() else "cpu"

        if not isinstance(logits, torch.Tensor):
            logits_tensor = torch.from_numpy(logits).float()
        else:
            logits_tensor = logits.float()

        # self.temp is numpy float, self.w is numpy array, already CPU-bound
        # Ensure w is a tensor for multiplication if needed, or ensure p0,p1,p2 are numpy for numpy mult.
        # Since p0,p1,p2 will be tensors, convert w to tensor.
        w_tensor = (
            torch.from_numpy(self.w).float().to(target_device)
        )  # Move w to target device
        current_temp = self.temp  # This is a scalar (numpy float)
        if temp is not None:
            current_temp = temp

        all_probabilities = []
        with torch.no_grad():
            for i in range(0, logits_tensor.size(0), self.predict_batch_size):
                batch_logits = logits_tensor[i : i + self.predict_batch_size].to(
                    target_device
                )

                p0 = torch.nn.Softmax(dim=1)(batch_logits / current_temp)
                p1 = torch.nn.Softmax(dim=1)(batch_logits)
                p2 = torch.ones_like(batch_logits) / batch_logits.shape[1]

                batch_probabilities = (
                    w_tensor[0] * p0 + w_tensor[1] * p1 + w_tensor[2] * p2
                )
                all_probabilities.append(batch_probabilities.cpu())

        return torch.cat(all_probabilities, dim=0)
