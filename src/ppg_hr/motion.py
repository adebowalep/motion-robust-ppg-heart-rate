"""Motion artefact removal using the accelerometer."""
import numpy as np

from .config import (ANC_RIDGE, MOTION_EXPONENT, MOTION_SUPPRESSION,
                     RIDGE_EPSILON, TINY)


def lag_matrix(signals, lags):
    """
    Stack time-shifted copies of several signals.

    Args:
        signals: array (n_signals, n_samples).
        lags: samples of shift applied on both sides (-lags ... +lags).

    Returns:
        Array (n_signals * (2 * lags + 1), n_samples). Samples shifted in from
        outside the recording repeat the edge value.
    """
    n_samples = signals.shape[1]
    offsets = np.arange(-lags, lags + 1)[:, np.newaxis]
    index = np.clip(np.arange(n_samples) - offsets, 0, n_samples - 1)
    return signals[:, index].reshape(-1, n_samples)


def remove_motion_artifacts(ppg_windows, reference_windows, ridge=ANC_RIDGE):
    """
    Per-window adaptive noise cancellation using the accelerometer.

    Each PPG window is regressed on the lagged accelerometer signals (a short
    FIR model of how movement leaks into the optical signal) and the fitted
    motion component is subtracted. Cardiac pulsation that the accelerometer
    cannot predict stays in the residual. When the pulse and the arm swing have
    the same frequency the pulse is partly removed too; the tracker has to
    bridge those periods.

    Args:
        ppg_windows: array (n_windows, window_samples).
        reference_windows: array (n_references, n_windows, window_samples) of
            lagged accelerometer signals.
        ridge: regularisation relative to the mean reference energy.

    Returns:
        Array (n_windows, window_samples) of residual PPG.
    """
    design = reference_windows.transpose(1, 0, 2)  # (windows, refs, samples)
    gram = np.matmul(design, design.transpose(0, 2, 1))
    n_references = gram.shape[1]
    mean_energy = np.trace(gram, axis1=1, axis2=2) / n_references
    penalty = ridge * mean_energy + RIDGE_EPSILON
    gram = gram + penalty[:, np.newaxis, np.newaxis] * np.eye(n_references)
    weights = np.linalg.solve(gram,
                              np.matmul(design, ppg_windows[..., np.newaxis]))
    fitted = np.matmul(design.transpose(0, 2, 1), weights)[..., 0]
    return ppg_windows - fitted


def suppress_motion(ppg_power, acc_power, strength=MOTION_SUPPRESSION,
                    exponent=MOTION_EXPONENT):
    """
    Down-weight PPG spectral power where the accelerometer is also strong.

    Args:
        ppg_power: array (n_windows, n_bins) of PPG power.
        acc_power: array (n_windows, n_bins) of accelerometer power summed
            over the three axes.
        strength: fraction removed at the dominant motion frequency.
        exponent: compression applied to the normalised motion spectrum.

    Returns:
        Array (n_windows, n_bins) of motion-suppressed power, normalised so
        each window peaks at one (all zeros if there is no PPG power).
    """
    motion = acc_power / np.maximum(acc_power.max(axis=1, keepdims=True), TINY)
    cleaned = ppg_power * (1.0 - strength * motion ** exponent)
    return cleaned / np.maximum(cleaned.max(axis=1, keepdims=True), TINY)
