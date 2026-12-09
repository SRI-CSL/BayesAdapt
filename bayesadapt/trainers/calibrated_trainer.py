from bayesadapt.calibration import ValCalibrationMixin
from .trainer import Trainer
from .vi_trainer import VITrainer


class CalibratedTrainer(ValCalibrationMixin, Trainer):
    """Standard Trainer augmented with opt-in ValCalibrationMixin."""


class CalibratedVITrainer(ValCalibrationMixin, VITrainer):
    """Standard VITrainer augmented with opt-in ValCalibrationMixin."""
