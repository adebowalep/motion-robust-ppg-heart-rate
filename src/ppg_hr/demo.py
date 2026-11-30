"""Logic behind the interactive demo: simulation, CSV input and analysis.

Nothing here depends on a user interface, so it can be tested directly.
"""
import numpy as np
import pandas as pd

from .config import (ANC_LAGS, FFT_LENGTH, HOP_SECONDS, MAX_BPM, MIN_BPM,
                     SAMPLING_RATE_HZ, WINDOW_SECONDS)
from .motion import lag_matrix, remove_motion_artifacts
from .pipeline import estimate_pulse_rate
from .preprocessing import (bandpass_filter, power_spectrum, segment_signal,
                            validate_signals)

COLUMNS = ['ppg', 'acc_x', 'acc_y', 'acc_z']
MIN_RATE_HZ = 20.0
MAX_RATE_HZ = 500.0
MAX_MINUTES = 60.0


def parameters_for(fs):
    """
    Estimator arguments that keep delays and frequency spacing at any rate.

    Args:
        fs: sampling frequency in Hz.

    Returns:
        dict of keyword arguments for estimate_pulse_rate.
    """
    return {'fs': float(fs),
            'anc_lags': max(1, int(round(ANC_LAGS * fs / SAMPLING_RATE_HZ))),
            'fft_length': int(2 ** round(np.log2(
                FFT_LENGTH * fs / SAMPLING_RATE_HZ)))}


def simulate_recording(heart_bpm=100.0, cadence_bpm=160.0, motion=2.0,
                       noise=0.2, duration_s=90, heart_change_bpm=0.0,
                       fs=SAMPLING_RATE_HZ, seed=0):
    """
    Synthetic PPG and accelerometer with a known heart rate.

    The signal is a toy model: a pulse wave with one harmonic, movement leaking
    linearly into the PPG with a short delay, and white noise. Movement starts
    after a quarter of the recording.

    Args:
        heart_bpm: heart rate at the start.
        cadence_bpm: arm swing rate.
        motion: movement amplitude in the PPG relative to the pulse.
        noise: standard deviation of white noise relative to the pulse.
        duration_s: length in seconds.
        heart_change_bpm: linear change of heart rate over the recording.
        fs: sampling frequency in Hz.
        seed: random seed.

    Returns:
        signals: array (4, n_samples): PPG, accelerometer x, y, z.
        truth: true heart rate at every sample in BPM.
    """
    rng = np.random.RandomState(seed)
    time = np.arange(int(duration_s * fs)) / fs
    truth = np.clip(heart_bpm + heart_change_bpm * time / time[-1],
                    MIN_BPM, MAX_BPM)
    phase = 2 * np.pi * np.cumsum(truth / 60.0) / fs
    pulse = np.sin(phase) + 0.25 * np.sin(2 * phase)
    moving = np.clip((time - duration_s / 4.0) / 5.0, 0, 1)
    swing = 2 * np.pi * cadence_bpm / 60.0 * time

    def arm(delay_s):
        shifted = swing - 2 * np.pi * cadence_bpm / 60.0 * delay_s
        return moving * (np.sin(shifted) + 0.3 * np.sin(0.5 * shifted + 0.7))

    ppg = pulse + motion * arm(0.016) + noise * rng.randn(time.size)
    acc = np.vstack([gain * arm(0.0) + 0.02 * rng.randn(time.size)
                     for gain in (1.0, 0.6, 0.3)])
    return np.vstack([ppg, acc]), truth


def window_truth(truth, fs):
    """Mean true heart rate inside each analysis window."""
    return segment_signal(truth, fs).mean(axis=-1)


def read_csv(source, fs):
    """
    Read and check an uploaded recording.

    Args:
        source: path or file object of a CSV with columns ppg, acc_x, acc_y,
            acc_z (any order, case-insensitive), one row per sample.
        fs: sampling frequency in Hz.

    Returns:
        Array (4, n_samples).

    Raises:
        ValueError: with a message suitable for the user.
    """
    if not MIN_RATE_HZ <= fs <= MAX_RATE_HZ:
        raise ValueError('Sampling rate must be between %g and %g Hz.'
                         % (MIN_RATE_HZ, MAX_RATE_HZ))
    max_rows = int(MAX_MINUTES * 60 * fs)
    try:
        frame = pd.read_csv(source, nrows=max_rows + 1)
    except (pd.errors.ParserError, pd.errors.EmptyDataError,
            UnicodeDecodeError):
        raise ValueError('The file could not be read as a CSV.')
    frame.columns = [str(c).strip().lower() for c in frame.columns]
    missing = [c for c in COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError('Missing columns: %s.' % ', '.join(missing))
    if len(frame) > max_rows:
        raise ValueError('The demo accepts at most %g minutes.' % MAX_MINUTES)
    try:
        values = frame[COLUMNS].astype(float).values.T
    except (ValueError, TypeError):
        raise ValueError('All four columns must contain numbers only.')
    return validate_signals(values, fs, WINDOW_SECONDS)


def analyse(signals, fs):
    """
    Run the estimator and keep the intermediate spectra for display.

    Args:
        signals: array (4, n_samples).
        fs: sampling frequency in Hz.

    Returns:
        dict with window_end (s), bpm, confidence, frequency (BPM) and the
        arrays raw, motion and cleaned of shape (n_windows, n_frequencies).
    """
    parameters = parameters_for(fs)
    bpm, confidence = estimate_pulse_rate(*signals, **parameters)
    filtered = bandpass_filter(signals, fs)
    windows = segment_signal(filtered, fs)
    references = segment_signal(
        lag_matrix(filtered[1:], parameters['anc_lags']), fs)
    length = parameters['fft_length']
    frequency, raw = power_spectrum(windows[0], fs, length)
    cleaned = power_spectrum(
        remove_motion_artifacts(windows[0], references), fs, length)[1]
    motion = power_spectrum(windows[1:], fs, length)[1].sum(axis=0)
    return {'window_end': WINDOW_SECONDS + HOP_SECONDS * np.arange(bpm.size),
            'bpm': bpm, 'confidence': confidence, 'frequency': frequency,
            'raw': raw, 'motion': motion, 'cleaned': cleaned}
