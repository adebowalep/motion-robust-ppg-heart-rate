"""Default parameters. Every value can be overridden by a function argument."""
import numpy as np

# Recording properties (wrist PPG and accelerometer at 125 Hz).
SAMPLING_RATE_HZ = 125.0

# Windowing: matches the reference labels (8 s window, 6 s overlap).
WINDOW_SECONDS = 8.0
HOP_SECONDS = 2.0

# Supported pulse rate range.
MIN_BPM = 40.0
MAX_BPM = 240.0
SECONDS_PER_MINUTE = 60.0

# Tunable parameters (compared in scripts/run_experiments.py).
FILTER_ORDER = 3
FFT_LENGTH = 8192                # About 0.92 BPM per bin at 125 Hz.
ANC_LAGS = 4                     # Accelerometer lags (samples, each side).
ANC_RIDGE = 1e-3                 # Regularisation of the noise cancellation.
MOTION_SUPPRESSION = 0.1         # 0 = ignore motion, 1 = remove it completely.
MOTION_EXPONENT = 0.5            # < 1 widens the reach of weaker motion peaks.
EVIDENCE_EXPONENT = 1.0          # How sharply spectra update the tracker.
EVIDENCE_FLOOR = 0.1             # Keeps every frequency possible.
TRANSITION_STD_BPM = 4.0         # Typical pulse change between two windows.
TRANSITION_RESET_PROB = 1e-6     # Chance of jumping anywhere (loss recovery).
REFINE_HALF_WIDTH_BPM = 4.0      # Neighbourhood used to refine the estimate.
REFINE_FLOOR = 0.1               # Pulls refinement towards the belief shape.
CONFIDENCE_HALF_WIDTH_BPM = 6.0  # Neighbourhood used to score confidence.

# Numerical guards.
RIDGE_EPSILON = 1e-12            # Keeps regression solvable if ACC is zero.
TINY = np.finfo(float).tiny
