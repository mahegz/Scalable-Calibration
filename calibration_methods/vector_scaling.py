import torch
import numpy as np
from scipy.optimize import minimize
from tqdm import tqdm

from torch.utils.data import Dataset, DataLoader


class LogitsDataset(Dataset):
    def __init__(self, logits, labels):
        self.logits = logits
        self.labels = labels

    def __len__(self):
        return len(self.logits)

    def __getitem__(self, idx):
        return self.logits[idx], self.labels[idx]


class DiagonalModel(torch.nn.Module):
    """
    Create a diagonal model

    Params:
        classes (int): number of classes, used for input layer shape and output shape
        use_logits (bool): Using logits as input of model, leave out conversion to logarithmic scale.
    Returns:
        model (object): Pytorch model
    """

    def __init__(self, num_classes, W_init=[], b_init=[], use_logits=True):
        super(DiagonalModel, self).__init__()
        self.use_logits = use_logits
        if len(W_init) != 0:
            self.W = torch.nn.Parameter(W_init)
        else:
            self.W = torch.nn.Parameter(torch.ones(num_classes))
        if len(b_init) != 0:
            self.b = torch.nn.parameter.Parameter(b_init)
        else:
            self.b = torch.nn.parameter.Parameter(torch.zeros(num_classes))

    def forward(self, logits):
        out = torch.matmul(logits, torch.diag(self.W)) + self.b
        return out


class VectorScaling:

    def __init__(
        self,
        max_epochs=200,
        patience=20,
        lr=0.01,
        random_state=15,
        double_fit=False,
        fit_batch_size=256,
        predict_batch_size=1024,
    ):
        """
        Initialize class

        Params:
            max_epochs (int): maximum number of epochs done by optimizer.
            patience (int): how many worse epochs before early stopping
            lr (float): learning rate of Adam optimizer
            random_state (int): random seed for numpy and PyTorch
            double_fit (bool): fit twice the model, in the beginning with lr (default=0.01), and the second time 10x lower lr (lr/10)
            fit_batch_size (int): Batch size for training in the fit method.
            predict_batch_size (int): Batch size for inference in predict_proba and predict methods.
        """

        self.max_epochs = max_epochs
        self.patience = patience
        self.lr = lr
        self.weights = []
        self.random_state = random_state
        self.double_fit = double_fit
        self.min_delta = 0.0
        self.model = None
        self.fit_batch_size = fit_batch_size
        self.predict_batch_size = predict_batch_size

        # Setting random seed
        torch.manual_seed(random_state)
        np.random.seed(random_state)

    def _brier_score_loss(self, logits, labels):
        # Labels are expected to be class indices
        # Logits are raw outputs from the model
        labels_onehot = torch.zeros_like(logits, device=logits.device)
        labels_onehot.scatter_(1, labels.long().view(-1, 1), 1)

        probabilities = torch.nn.Softmax(dim=1)(logits)

        loss = torch.mean(torch.sum((probabilities - labels_onehot) ** 2, dim=1))
        return loss

    def fit(
        self,
        logits,
        labels,
        W_init=[],
        b_init=[],
        verbose=False,
        double_fit=None,
    ):
        """
        Trains the model and finds optimal temperature

        Params:
            logits: the output from neural network for each class (shape [samples, classes])
            true: one-hot-encoding of true labels.

        Returns:
            the results of optimizer after minimizing is finished.
        """
        target_device = "cuda" if torch.cuda.is_available() else "cpu"
        original_input_device = logits.device

        logits_on_target = logits.to(target_device)
        labels_on_target = labels.to(target_device)

        num_classes = logits_on_target.shape[1]
        if self.model is None:
            self.model = DiagonalModel(
                num_classes=num_classes, W_init=W_init, b_init=b_init
            )

        self.model.to(target_device)

        pin_memory_flag = True if target_device == "cpu" else False

        logits_dataloader = DataLoader(
            LogitsDataset(logits_on_target, labels_on_target),
            batch_size=self.fit_batch_size,
            shuffle=True,
            pin_memory=pin_memory_flag,
        )

        if double_fit == None:
            double_fit = self.double_fit

        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        best_loss = None
        patience_counter = 0

        pbar = tqdm(range(self.max_epochs), desc="Training", disable=not verbose)
        for epoch in pbar:
            if patience_counter == self.patience:
                break
            loss_epoch = []
            for batch, (X, y) in enumerate(logits_dataloader):
                optimizer.zero_grad()
                out = self.model(X)
                loss = self._brier_score_loss(out, y)
                loss.backward()
                optimizer.step()
                loss_epoch.append(loss.item())

            loss = np.mean(loss_epoch)
            if best_loss is None:
                best_loss = loss
            else:
                if loss - best_loss < -self.min_delta:
                    patience_counter = 0
                    best_loss = loss
                else:
                    patience_counter += 1

            if verbose:
                pbar.set_postfix(
                    {
                        "loss": f"{loss:.4f}",
                        "patience": f"{patience_counter}/{self.patience}",
                    }
                )

        self.model.eval()
        self.model.cpu()

        if double_fit:
            if verbose:
                print("Fit with 10x smaller learning rate")
            self.lr = self.lr / 10
            return self.fit(
                logits,
                labels,
                W_init=self.model.W,
                b_init=self.model.b,
                verbose=verbose,
                double_fit=False,
            )

        return self

    def predict_proba(self, inputs):
        """
        Scales inputs based on the model and returns calibrated probabilities

        Params:
            logits: logits values of data (output from neural network) for each class (shape [samples, classes])

        Returns:
            calibrated probabilities (torch.Tensor on CPU with shape [samples, classes])
        """
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")

        target_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(target_device)
        self.model.eval()

        # Ensure inputs is a tensor
        if not isinstance(inputs, torch.Tensor):
            inputs_tensor = torch.from_numpy(inputs).float()
        else:
            inputs_tensor = inputs.float()

        all_probabilities = []
        with torch.no_grad():
            for i in range(0, inputs_tensor.size(0), self.predict_batch_size):
                batch_inputs = inputs_tensor[i : i + self.predict_batch_size].to(
                    target_device
                )
                batch_probabilities = torch.nn.Softmax(dim=1)(self.model(batch_inputs))
                all_probabilities.append(batch_probabilities.cpu())

        self.model.cpu()
        return torch.cat(all_probabilities, dim=0)

    def predict(self, inputs):
        """
        Scales inputs based on the model and returns calibrator outputs (logit scale)

        Params:
            logits: logits values of data (output from neural network) for each class (shape [samples, classes])

        Returns:
            calibrator outputs (logit scale) (torch.Tensor on CPU with shape [samples, classes])
        """
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")

        target_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(target_device)
        self.model.eval()

        # Ensure inputs is a tensor
        if not isinstance(inputs, torch.Tensor):
            inputs_tensor = torch.from_numpy(inputs).float()
        else:
            inputs_tensor = inputs.float()

        all_scaled_outputs = []
        with torch.no_grad():
            for i in range(0, inputs_tensor.size(0), self.predict_batch_size):
                batch_inputs = inputs_tensor[i : i + self.predict_batch_size].to(
                    target_device
                )
                batch_scaled_outputs = self.model(batch_inputs)
                all_scaled_outputs.append(batch_scaled_outputs.cpu())

        self.model.cpu()
        return torch.cat(all_scaled_outputs, dim=0)
