"""End-to-end estimator.

For every recording:

1. Band-pass PPG and accelerometer to 40-240 BPM (zero-phase Butterworth).
2. Cut 8 s windows every 2 s.
3. Regress each PPG window on time-lagged accelerometer axes and keep the
   residual (adaptive noise cancellation).
4. Compute power spectra and mildly down-weight remaining motion frequencies.
5. Track the pulse with a causal forward (hidden Markov) filter.
6. Report the refined estimate and a confidence score in [0, 1].

Tracking is causal, but the zero-phase filter uses the whole recording, so the
pipeline is an offline implementation. The confidence ranks estimates; it is not
a calibrated probability.
"""
import numpy as np

from .config import (ANC_LAGS, ANC_RIDGE, CONFIDENCE_HALF_WIDTH_BPM,
                     EVIDENCE_EXPONENT, EVIDENCE_FLOOR, FFT_LENGTH,
                     FILTER_ORDER, HOP_SECONDS, MAX_BPM, MIN_BPM,
                     MOTION_EXPONENT, MOTION_SUPPRESSION,
                     REFINE_HALF_WIDTH_BPM, SAMPLING_RATE_HZ,
                     TRANSITION_RESET_PROB, TRANSITION_STD_BPM, WINDOW_SECONDS)
from .motion import lag_matrix, remove_motion_artifacts, suppress_motion
from .preprocessing import (bandpass_filter, power_spectrum, segment_signal,
                            validate_signals)
from .tracking import compute_confidence, refine_estimates, track_pulse


def estimate_pulse_rate(ppg, accx, accy, accz, fs=SAMPLING_RATE_HZ,
                        window_seconds=WINDOW_SECONDS, hop_seconds=HOP_SECONDS,
                        filter_order=FILTER_ORDER, fft_length=FFT_LENGTH,
                        motion_suppression=MOTION_SUPPRESSION,
                        motion_exponent=MOTION_EXPONENT,
                        anc_lags=ANC_LAGS, anc_ridge=ANC_RIDGE,
                        evidence_floor=EVIDENCE_FLOOR,
                        evidence_exponent=EVIDENCE_EXPONENT,
                        transition_std_bpm=TRANSITION_STD_BPM,
                        reset_prob=TRANSITION_RESET_PROB,
                        refine_half_width=REFINE_HALF_WIDTH_BPM,
                        confidence_half_width=CONFIDENCE_HALF_WIDTH_BPM):
    """
    Estimate pulse rate and confidence for every window of a recording.

    No reference heart rate is used.

    Args:
        ppg: 1-D PPG samples.
        accx: 1-D accelerometer x samples.
        accy: 1-D accelerometer y samples.
        accz: 1-D accelerometer z samples.
        fs: sampling frequency in Hz.
        window_seconds: analysis window length in seconds.
        hop_seconds: time between outputs in seconds (at most 2 s to meet the
            specification).
        filter_order: Butterworth band-pass order.
        fft_length: zero-padded FFT length.
        motion_suppression: strength of motion suppression in [0, 1].
        motion_exponent: compression of the motion spectrum.
        anc_lags: accelerometer lags (samples, each side) used for noise
            cancellation; None disables cancellation.
        anc_ridge: ridge regularisation of the noise cancellation.
        evidence_floor: minimum tracker evidence given to any frequency.
        evidence_exponent: sharpening of spectra inside the tracker.
        transition_std_bpm: pulse rate drift between windows in BPM.
        reset_prob: tracker probability of an arbitrary jump.
        refine_half_width: neighbourhood used to refine the estimate in BPM.
        confidence_half_width: confidence neighbourhood in BPM.

    Returns:
        estimates: 1-D array of pulse rates in BPM, within [40, 240].
        confidence: 1-D array of scores in [0, 1], same length.
    """
    signals = validate_signals((ppg, accx, accy, accz), fs, window_seconds)
    filtered = bandpass_filter(signals, fs, order=filter_order)
    windows = segment_signal(filtered, fs, window_seconds, hop_seconds)
    ppg_windows = windows[0]
    if anc_lags is not None:
        references = segment_signal(lag_matrix(filtered[1:], anc_lags), fs,
                                    window_seconds, hop_seconds)
        ppg_windows = remove_motion_artifacts(ppg_windows, references,
                                              anc_ridge)

    bpm, ppg_power = power_spectrum(ppg_windows, fs, fft_length)
    # Summing per-axis power keeps the true motion frequencies; a vector
    # magnitude is non-linear and creates sum and difference frequencies.
    acc_power = power_spectrum(windows[1:], fs, fft_length)[1].sum(axis=0)

    evidence = suppress_motion(ppg_power, acc_power, motion_suppression,
                               motion_exponent)
    beliefs = track_pulse(bpm, evidence, evidence_exponent, evidence_floor,
                          transition_std_bpm, reset_prob)
    estimates = np.clip(refine_estimates(bpm, beliefs, evidence,
                                         refine_half_width),
                        MIN_BPM, MAX_BPM)
    confidence = compute_confidence(bpm, estimates, evidence, beliefs,
                                    confidence_half_width)
    return estimates, confidence
