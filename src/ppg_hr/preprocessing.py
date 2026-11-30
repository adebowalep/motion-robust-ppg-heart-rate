"""Input validation, band-pass filtering, windowing and power spectra."""
import numpy as np
import scipy.signal

from .config import (FFT_LENGTH, FILTER_ORDER, HOP_SECONDS, MAX_BPM, MIN_BPM,
                     SAMPLING_RATE_HZ, SECONDS_PER_MINUTE, WINDOW_SECONDS)


def validate_signals(signals, fs, window_seconds):
    """
    Check that the sensor channels can be processed.

    Args:
        signals: sequence of 1-D arrays (PPG, accx, accy, accz).
        fs: sampling frequency in Hz.
        window_seconds: analysis window length in seconds.

    Returns:
        2-D float array of shape (n_channels, n_samples).

    Raises:
        ValueError: for unequal or non 1-D channels, non-finite samples, a
            sampling rate too low for the supported range, or a recording
            shorter than one window.
    """
    arrays = [np.asarray(channel, dtype=float) for channel in signals]
    if any(a.ndim != 1 for a in arrays) or len({a.size for a in arrays}) != 1:
        raise ValueError('All channels must be 1-D arrays of equal length.')
    stacked = np.vstack(arrays)
    if fs <= 2.0 * MAX_BPM / SECONDS_PER_MINUTE:
        raise ValueError('Sampling rate too low to resolve %g BPM.' % MAX_BPM)
    if stacked.shape[1] < int(round(window_seconds * fs)):
        raise ValueError('Recording is shorter than one analysis window.')
    if not np.all(np.isfinite(stacked)):
        raise ValueError('Signals contain NaN or infinite values.')
    return stacked


def bandpass_filter(signal, fs=SAMPLING_RATE_HZ, low_bpm=MIN_BPM,
                    high_bpm=MAX_BPM, order=FILTER_ORDER):
    """
    Zero-phase Butterworth band-pass over the plausible pulse rate range.

    Second-order sections are used for numerical stability. The filter also
    removes the DC offset and slow baseline drift.

    Args:
        signal: array filtered along its last axis.
        fs: sampling frequency in Hz.
        low_bpm: lower cutoff in beats per minute.
        high_bpm: upper cutoff in beats per minute.
        order: Butterworth order (the forward-backward pass doubles it).

    Returns:
        Filtered array with the same shape as the input.
    """
    nyquist = fs / 2.0
    band = [low_bpm / SECONDS_PER_MINUTE / nyquist,
            high_bpm / SECONDS_PER_MINUTE / nyquist]
    sos = scipy.signal.butter(order, band, btype='bandpass', output='sos')
    return scipy.signal.sosfiltfilt(sos, signal, axis=-1)


def segment_signal(signals, fs=SAMPLING_RATE_HZ, window_seconds=WINDOW_SECONDS,
                   hop_seconds=HOP_SECONDS):
    """
    Cut signals into overlapping windows.

    Args:
        signals: array of shape (..., n_samples).
        fs: sampling frequency in Hz.
        window_seconds: window length in seconds.
        hop_seconds: step between window starts in seconds.

    Returns:
        Array of shape (..., n_windows, window_samples).
    """
    window = int(round(window_seconds * fs))
    hop = int(round(hop_seconds * fs))
    n_windows = (signals.shape[-1] - window) // hop + 1
    index = np.arange(window) + hop * np.arange(n_windows)[:, np.newaxis]
    return signals[..., index]


def power_spectrum(windows, fs=SAMPLING_RATE_HZ, fft_length=FFT_LENGTH,
                   low_bpm=MIN_BPM, high_bpm=MAX_BPM):
    """
    Hann-windowed, zero-padded power spectrum limited to the pulse band.

    Zero padding refines the frequency grid; it does not improve the physical
    resolution, which is set by the window length.

    Args:
        windows: array of shape (..., window_samples).
        fs: sampling frequency in Hz.
        fft_length: number of FFT points (at least the window length).
        low_bpm: lowest frequency to keep, in BPM.
        high_bpm: highest frequency to keep, in BPM.

    Returns:
        bpm: 1-D array of frequencies in BPM.
        power: array of shape (..., len(bpm)).
    """
    fft_length = max(fft_length, windows.shape[-1])
    centred = windows - windows.mean(axis=-1, keepdims=True)
    tapered = centred * np.hanning(windows.shape[-1])
    power = np.abs(np.fft.rfft(tapered, n=fft_length, axis=-1)) ** 2
    bpm = np.fft.rfftfreq(fft_length, d=1.0 / fs) * SECONDS_PER_MINUTE
    in_band = (bpm >= low_bpm) & (bpm <= high_bpm)
    return bpm[in_band], power[..., in_band]
