import torch

from calibration_methods.temperature_scaling import TemperatureScaling
from calibration_methods.irm import IRM
from tqdm import tqdm


class IRMTS:

    def __init__(self):
        """
        Initialize class

        Params:
            temp (float): starting temperature, default 1
            maxiter (int): maximum iterations done by optimizer, however 8 iterations have been maximum.
        """
        # Initialize calibrators
        self.ts_calibrator = TemperatureScaling(loss="mse")
        self.irm_calibrator = IRM()

    # Find the temperature
    def fit(self, logits, labels):
        """
        Trains the composed model.
        Logits and labels are expected to be PyTorch tensors.
        Device management is handled by the individual calibrators.
        """
        # TemperatureScaling.fit handles its own device management for inputs
        # and its predict method returns a CPU tensor.
        self.ts_calibrator.fit(logits, labels)
        ts_output_cpu = self.ts_calibrator.predict(
            logits
        )  # This is already a CPU tensor

        # IRM.fit handles its own device management for inputs.
        # It can accept the CPU tensor from ts_output_cpu.
        self.irm_calibrator.fit(ts_output_cpu, labels)
        return self  # Return self for chaining

    def predict_proba(self, logits):
        """
        Returns:
            calibrated probabilities (torch.Tensor on CPU with shape [samples, classes])
        """
        # TemperatureScaling.predict handles its own device management for input `logits`
        # and returns a CPU tensor.
        ts_output_cpu = self.ts_calibrator.predict(logits)

        # IRM.predict_proba handles its own device management for input (the CPU tensor ts_output_cpu)
        # and returns a CPU tensor.
        final_probabilities_cpu = self.irm_calibrator.predict_proba(ts_output_cpu)

        return final_probabilities_cpu
