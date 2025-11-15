import torch
from scipy.optimize import minimize


class TemperatureScaling:

    def __init__(
        self, temp=1, loss="ce", maxiter=50, solver="BFGS", predict_batch_size=1024
    ):
        """
        Initialize class

        Params:
            temp (float): starting temperature, default 1
            maxiter (int): maximum iterations done by optimizer, however 8 iterations have been maximum.
            predict_batch_size (int): Batch size for inference in predict_proba and predict methods.
        """
        self.temp = temp
        self.loss = loss
        self.maxiter = maxiter
        self.solver = solver
        self.predict_batch_size = predict_batch_size

    def _ce_loss_fun(self, T, logits, labels):
        # Calculates the cross-entropy loss
        # Logits and labels are already on the target_device from fit()
        loss = torch.nn.CrossEntropyLoss()(logits / T, labels)
        return loss

    def _mse_loss_fun(self, T, logits, labels):
        # Calculates the MSE loss
        # Logits and labels are already on the target_device from fit()
        labels_onehot = torch.zeros_like(
            logits, device=logits.device
        )  # device is target_device
        labels_onehot.scatter_(1, labels.long().view(len(labels), 1), 1)
        loss = torch.mean(
            torch.sum(
                (torch.nn.Softmax(dim=1)(logits / T) - labels_onehot) ** 2,
                dim=1,
                keepdim=True,
            )
        )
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
        # For scipy.optimize.minimize, all inputs to the objective function must be CPU-based.
        # So, we convert logits and labels to CPU tensors here.
        logits_cpu = (
            logits.cpu()
            if isinstance(logits, torch.Tensor)
            else torch.from_numpy(logits).float().cpu()
        )
        labels_cpu = (
            labels.cpu()
            if isinstance(labels, torch.Tensor)
            else torch.from_numpy(labels).long().cpu()
        )

        # self.temp is initialized as a scalar or will be a numpy float from previous fit.
        # x0 for minimize should be a scalar.
        initial_temp = self.temp
        if isinstance(initial_temp, torch.Tensor):
            initial_temp = initial_temp.item()

        if self.loss == "ce":
            opt = minimize(
                self._ce_loss_fun,
                x0=initial_temp,
                args=(logits_cpu, labels_cpu),
                options={"maxiter": self.maxiter},
                method=self.solver,
            )
        elif self.loss == "mse":
            opt = minimize(
                self._mse_loss_fun,
                x0=initial_temp,
                args=(logits_cpu, labels_cpu),
                options={"maxiter": self.maxiter},
                method=self.solver,
            )
        self.temp = opt.x[0]

        if verbose:
            print("Temperature:", self.temp)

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
        target_device = "cuda" if torch.cuda.is_available() else "cpu"

        # Ensure logits is a tensor
        if not isinstance(logits, torch.Tensor):
            logits_tensor = torch.from_numpy(logits).float()
        else:
            logits_tensor = logits.float()

        current_temp = self.temp
        if temp is not None:
            current_temp = temp

        all_probabilities = []
        with torch.no_grad():
            for i in range(0, logits_tensor.size(0), self.predict_batch_size):
                batch_logits = logits_tensor[i : i + self.predict_batch_size].to(
                    target_device
                )
                batch_probabilities = torch.nn.Softmax(dim=1)(
                    batch_logits / current_temp
                )
                all_probabilities.append(batch_probabilities.cpu())

        return torch.cat(all_probabilities, dim=0)

    def predict(self, logits, temp=None):
        """
        Scales inputs based on the model and returns calibrator outputs (logit scale)

        Params:
            logits: logits values of data (output from neural network) for each class (shape [samples, classes])

        Returns:
            calibrator outputs (logit scale) (torch.Tensor on CPU with shape [samples, classes])
        """
        target_device = "cuda" if torch.cuda.is_available() else "cpu"

        if not isinstance(logits, torch.Tensor):
            logits_tensor = torch.from_numpy(logits).float()
        else:
            logits_tensor = logits.float()

        current_temp = self.temp
        if temp is not None:
            current_temp = temp

        all_scaled_outputs = []
        with torch.no_grad():
            for i in range(0, logits_tensor.size(0), self.predict_batch_size):
                batch_logits = logits_tensor[i : i + self.predict_batch_size].to(
                    target_device
                )
                batch_scaled_outputs = batch_logits / current_temp
                all_scaled_outputs.append(batch_scaled_outputs.cpu())

        return torch.cat(all_scaled_outputs, dim=0)
