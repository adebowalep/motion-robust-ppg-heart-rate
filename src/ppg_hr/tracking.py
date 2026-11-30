"""Probabilistic pulse rate tracking and confidence scoring."""
import numpy as np

from .config import (CONFIDENCE_HALF_WIDTH_BPM, EVIDENCE_EXPONENT,
                     EVIDENCE_FLOOR, REFINE_FLOOR, REFINE_HALF_WIDTH_BPM, TINY,
                     TRANSITION_RESET_PROB, TRANSITION_STD_BPM)


def transition_matrix(bpm, std_bpm=TRANSITION_STD_BPM,
                      reset_prob=TRANSITION_RESET_PROB):
    """
    Probability of moving between frequency bins from one window to the next.

    Args:
        bpm: 1-D array of frequency bins in BPM.
        std_bpm: standard deviation of the Gaussian pulse rate drift.
        reset_prob: probability mass spread uniformly over all bins.

    Returns:
        Row-stochastic array of shape (len(bpm), len(bpm)).
    """
    difference = bpm[:, np.newaxis] - bpm[np.newaxis, :]
    drift = np.exp(-0.5 * (difference / std_bpm) ** 2)
    drift /= drift.sum(axis=1, keepdims=True)
    return (1.0 - reset_prob) * drift + reset_prob / bpm.size


def track_pulse(bpm, evidence, evidence_exponent=EVIDENCE_EXPONENT,
                floor=EVIDENCE_FLOOR, std_bpm=TRANSITION_STD_BPM,
                reset_prob=TRANSITION_RESET_PROB):
    """
    Causal forward filter over pulse rate frequencies.

    Args:
        bpm: 1-D array of frequency bins in BPM.
        evidence: array (n_windows, n_bins) of motion-suppressed spectra.
        evidence_exponent: sharpening applied to the spectra.
        floor: minimum evidence given to any bin.
        std_bpm: pulse rate drift between windows.
        reset_prob: probability of an arbitrary jump.

    Returns:
        Array (n_windows, n_bins) with the belief over bins after each window.
    """
    transition = transition_matrix(bpm, std_bpm, reset_prob)
    likelihood = evidence ** evidence_exponent + floor
    belief = np.full(bpm.size, 1.0 / bpm.size)
    beliefs = np.empty_like(likelihood)
    # The recursion depends on the previous step, so it cannot be vectorised.
    for step, observation in enumerate(likelihood):
        belief = belief.dot(transition) * observation
        belief /= belief.sum()
        beliefs[step] = belief
    return beliefs


def refine_estimates(bpm, beliefs, evidence, half_width=REFINE_HALF_WIDTH_BPM,
                     floor=REFINE_FLOOR):
    """
    Turn beliefs into pulse rates, snapping to the nearby spectral energy.

    The belief peak selects the frequency region; the estimate is then the
    centroid of belief x evidence inside that region, which is less quantised
    than the peak bin.

    Args:
        bpm: 1-D array of frequency bins in BPM.
        beliefs: array (n_windows, n_bins) from track_pulse.
        evidence: array (n_windows, n_bins) of motion-suppressed spectra.
        half_width: half width of the refinement region in BPM.
        floor: constant added to the evidence before weighting.

    Returns:
        1-D array of pulse rate estimates in BPM.
    """
    peaks = bpm[np.argmax(beliefs, axis=1)]
    near = np.abs(bpm[np.newaxis, :] - peaks[:, np.newaxis]) <= half_width
    weights = near * beliefs * (evidence + floor)
    return weights.dot(bpm) / weights.sum(axis=1)


def compute_confidence(bpm, estimates, evidence, beliefs,
                       half_width=CONFIDENCE_HALF_WIDTH_BPM):
    """
    Score how strongly the signal and the tracker support each estimate.

    The score is the geometric mean of two fractions measured within
    ``half_width`` of the estimate:

    * spectral support: share of the motion-cleaned spectrum of the current
      window. High when there is one clean, concentrated peak.
    * tracker support: share of the belief. High when the recent history and
      the current window agree on a single pulse rate.

    Both fall when the signal is diffuse, when strong competing peaks exist or
    when the tracker is coasting on history without support from the signal.

    Args:
        bpm: 1-D array of frequency bins in BPM.
        estimates: 1-D array of pulse rate estimates in BPM.
        evidence: array (n_windows, n_bins) of motion-cleaned spectra.
        beliefs: array (n_windows, n_bins) from track_pulse.
        half_width: half width of the neighbourhood in BPM.

    Returns:
        1-D array of confidence scores in [0, 1].
    """
    near = np.abs(bpm[np.newaxis, :] - estimates[:, np.newaxis]) <= half_width
    spectral, tracker = [
        (distribution * near).sum(axis=1)
        / np.maximum(distribution.sum(axis=1), TINY)
        for distribution in (evidence, beliefs)]
    return np.clip(np.sqrt(spectral * tracker), 0.0, 1.0)
