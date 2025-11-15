from calibration_methods.temperature_scaling import TemperatureScaling
from calibration_methods.irova import IROvA
import torch
from tqdm import tqdm


class IROvATS:

    def __init__(self):
        """
        Initialize class
        """
        # Initialize calibrators
        self.ts_calibrator = TemperatureScaling(loss="mse")
        self.irova_calibrator = IROvA()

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

        # IROvA.fit handles its own device management for inputs.
        # It can accept the CPU tensor from ts_output_cpu.
        self.irova_calibrator.fit(ts_output_cpu, labels)
        return self  # Return self for chaining

    def predict_proba(self, logits):
        """
        Returns:
            calibrated probabilities (torch.Tensor on CPU with shape [samples, classes])
        """
        # TemperatureScaling.predict handles its own device management for input `logits`
        # and returns a CPU tensor.
        ts_output_cpu = self.ts_calibrator.predict(logits)

        # IROvA.predict_proba handles its own device management for input (the CPU tensor ts_output_cpu)
        # and returns a CPU tensor.
        final_probabilities_cpu = self.irova_calibrator.predict_proba(ts_output_cpu)

        return final_probabilities_cpu
