"""Motion-robust heart rate estimation from wrist PPG and accelerometer."""
from .evaluation import evaluate_dataset, mae_at_availability, score_recording
from .pipeline import estimate_pulse_rate

__version__ = '1.0.0'
__all__ = ['estimate_pulse_rate', 'evaluate_dataset', 'mae_at_availability',
           'score_recording']
