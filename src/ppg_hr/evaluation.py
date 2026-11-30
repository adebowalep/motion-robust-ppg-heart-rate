"""Scoring against ECG-derived reference heart rates."""
import warnings

import numpy as np

from .io import list_recordings, load_reference, load_signals
from .pipeline import estimate_pulse_rate

DEFAULT_AVAILABILITY = 90.0


def pair_with_reference(estimates, confidence, reference):
    """
    Pair estimate i with reference i (the window starting at 2i seconds).

    Args:
        estimates: 1-D array of pulse rate estimates.
        confidence: 1-D array of confidence scores.
        reference: 1-D array of reference BPM.

    Returns:
        errors: signed errors (estimate - reference) in BPM.
        confidence: confidence scores for the same windows.

    Raises:
        ValueError: if there is nothing to pair.
    """
    n_paired = min(len(estimates), len(reference))
    if n_paired == 0:
        raise ValueError('No overlapping estimates and reference values.')
    if len(estimates) != len(reference):
        warnings.warn('%d estimates but %d reference values; scoring the '
                      'first %d.' % (len(estimates), len(reference), n_paired))
    return estimates[:n_paired] - reference[:n_paired], confidence[:n_paired]


def score_recording(data_path, reference_path, **parameters):
    """
    Estimate one recording and compare it with its reference.

    Args:
        data_path: signal .mat file.
        reference_path: reference .mat file (used only for scoring).
        **parameters: overrides passed to estimate_pulse_rate.

    Returns:
        errors: signed errors (estimate - reference) in BPM.
        confidence: confidence scores for the same windows.
    """
    estimates, confidence = estimate_pulse_rate(*load_signals(data_path),
                                                **parameters)
    return pair_with_reference(estimates, confidence,
                               load_reference(reference_path))


def mae_at_availability(errors, confidence,
                        availability=DEFAULT_AVAILABILITY):
    """
    Mean absolute error of the most confident share of estimates.

    The confidence threshold is the (100 - availability) percentile; estimates
    at or above it are kept, so ties are retained.

    Args:
        errors: array of signed errors in BPM.
        confidence: array of confidence scores, same length.
        availability: percentage of estimates to keep, in (0, 100].

    Returns:
        Mean absolute error in BPM.
    """
    threshold = np.percentile(confidence, 100.0 - availability)
    return float(np.mean(np.abs(errors[confidence >= threshold])))


def summarise_errors(errors):
    """
    Standard error statistics.

    Args:
        errors: array of signed errors in BPM.

    Returns:
        dict with count, MAE, median and 90th percentile absolute error, RMSE,
        bias and the share of estimates within 5 BPM.
    """
    absolute = np.abs(errors)
    return {'windows': int(errors.size),
            'mae': float(absolute.mean()),
            'median_ae': float(np.median(absolute)),
            'p90_ae': float(np.percentile(absolute, 90)),
            'rmse': float(np.sqrt(np.mean(errors ** 2))),
            'bias': float(errors.mean()),
            'within_5_bpm': float(np.mean(absolute <= 5))}


def evaluate_dataset(data_dir, **parameters):
    """
    Score every recording in a folder.

    Args:
        data_dir: folder of DATA_*.mat and REF_*.mat files.
        **parameters: overrides passed to estimate_pulse_rate.

    Returns:
        errors: pooled signed errors.
        confidence: pooled confidence scores.
        per_recording: dict name -> (errors, confidence).
    """
    per_recording = {
        name: score_recording(data_path, reference_path, **parameters)
        for name, data_path, reference_path in list_recordings(data_dir)}
    errors = np.hstack([e for e, _ in per_recording.values()])
    confidence = np.hstack([c for _, c in per_recording.values()])
    return errors, confidence, per_recording
