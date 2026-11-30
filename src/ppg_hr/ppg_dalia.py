"""Loader and window descriptors for the PPG-DaLiA dataset.

Protocol: docs/protocol_ppg_dalia.md. The dataset ships Python pickle files.
Loading a pickle can execute code, so only open files downloaded from the
official dataset page.
"""
import glob
import os
import pickle
import re

import numpy as np
import scipy.signal

from .config import ANC_LAGS, HOP_SECONDS, SAMPLING_RATE_HZ, WINDOW_SECONDS
from .preprocessing import bandpass_filter, power_spectrum, segment_signal

PPG_RATE_HZ = 64
ACC_RATE_HZ = 32
FFT_LENGTH_64HZ = 4096          # Keeps the frequency grid near 0.92 BPM.
RAW_ACC_UNITS_PER_G = 64.0      # Empatica E4 raw accelerometer scale.
GRAVITY_RAW_THRESHOLD = 10.0    # A median norm above this means raw units.
STILL_THRESHOLD_G = 0.1
OVERLAP_TOLERANCE_BPM = 6.0
OVERLAP_MULTIPLES = (0.5, 1.0, 2.0)
ACTIVITIES = {0: 'transition', 1: 'sitting', 2: 'stairs', 3: 'table soccer',
              4: 'cycling', 5: 'driving', 6: 'lunch', 7: 'walking',
              8: 'working'}


def frozen_parameters():
    """
    Estimator arguments for 64 Hz data, following the protocol.

    Returns:
        dict of keyword arguments for estimate_pulse_rate.
    """
    return {'fs': float(PPG_RATE_HZ),
            'anc_lags': int(round(ANC_LAGS * PPG_RATE_HZ / SAMPLING_RATE_HZ)),
            'fft_length': FFT_LENGTH_64HZ}


def list_subjects(data_dir):
    """
    Find subject files, in numeric order.

    Args:
        data_dir: folder containing S<n>/S<n>.pkl (or S<n>.pkl directly).

    Returns:
        List of (subject name, path).

    Raises:
        FileNotFoundError: if no subject file exists.
    """
    paths = (glob.glob(os.path.join(data_dir, 'S*', 'S*.pkl'))
             + glob.glob(os.path.join(data_dir, 'S*.pkl')))
    found = {}
    for path in paths:
        match = re.fullmatch(r'(S\d+)\.pkl', os.path.basename(path))
        if match:
            found[match.group(1)] = path
    if not found:
        raise FileNotFoundError('No S<n>.pkl files found in ' + data_dir)
    return sorted(found.items(), key=lambda item: int(item[0][1:]))


def to_g(acc):
    """
    Convert accelerometer values to units of g when they are raw counts.

    Args:
        acc: array (3, n_samples).

    Returns:
        Array (3, n_samples) in g.
    """
    typical = np.median(np.linalg.norm(acc, axis=0))
    return acc / RAW_ACC_UNITS_PER_G if typical > GRAVITY_RAW_THRESHOLD else acc


def activity_per_window(activity, duration_s, n_windows):
    """
    Most frequent activity code inside each window.

    Args:
        activity: 1-D activity codes sampled uniformly over the recording.
        duration_s: recording length in seconds.
        n_windows: number of analysis windows.

    Returns:
        Integer array of length n_windows.
    """
    activity = np.asarray(activity).ravel().astype(int)
    rate = activity.size / duration_s
    codes = np.empty(n_windows, dtype=int)
    for index in range(n_windows):
        start = int(round(index * HOP_SECONDS * rate))
        stop = int(round((index * HOP_SECONDS + WINDOW_SECONDS) * rate))
        inside = activity[start:max(stop, start + 1)]
        codes[index] = np.bincount(inside).argmax() if inside.size else 0
    return codes


def load_subject(path):
    """
    Load one subject and bring all signals to the PPG sampling rate.

    Args:
        path: official S<n>.pkl file.

    Returns:
        dict with signals (4, n_samples: PPG, accelerometer x, y, z in g),
        reference (BPM per window) and activity (code per window).

    Raises:
        ValueError: if the file does not have the documented structure or the
            signal lengths disagree.
    """
    with open(path, 'rb') as handle:
        content = pickle.load(handle, encoding='latin1')
    try:
        ppg = np.asarray(content['signal']['wrist']['BVP'], dtype=float).ravel()
        acc = np.asarray(content['signal']['wrist']['ACC'], dtype=float)
        reference = np.asarray(content['label'], dtype=float).ravel()
        activity = content['activity']
    except (KeyError, TypeError) as error:
        raise ValueError('Unexpected file structure: missing %s' % error)
    if acc.ndim != 2 or acc.shape[1] != 3:
        raise ValueError('Accelerometer must have shape (n_samples, 3).')
    duration = ppg.size / PPG_RATE_HZ
    if abs(acc.shape[0] / ACC_RATE_HZ - duration) > HOP_SECONDS:
        raise ValueError('PPG and accelerometer durations disagree.')
    acc = scipy.signal.resample_poly(
        to_g(acc.T), PPG_RATE_HZ, ACC_RATE_HZ, axis=1)
    n_samples = min(ppg.size, acc.shape[1])
    signals = np.vstack([ppg[:n_samples], acc[:, :n_samples]])
    n_windows = int((n_samples / PPG_RATE_HZ - WINDOW_SECONDS)
                    // HOP_SECONDS) + 1
    return {'signals': signals, 'reference': reference,
            'activity': activity_per_window(activity, duration, n_windows)}


def motion_descriptors(signals, fs=PPG_RATE_HZ):
    """
    Motion intensity and dominant motion frequency of every window.

    Args:
        signals: array (4, n_samples) with accelerometer rows in g.
        fs: sampling frequency in Hz.

    Returns:
        intensity: root of the summed band-passed axis variances, in g.
        frequency: dominant accelerometer frequency in BPM.
    """
    windows = segment_signal(bandpass_filter(signals[1:], fs), fs)
    intensity = np.sqrt(windows.var(axis=-1).sum(axis=0))
    bpm, power = power_spectrum(windows, fs, FFT_LENGTH_64HZ)
    return intensity, bpm[np.argmax(power.sum(axis=0), axis=1)]


def overlap_groups(reference, intensity, frequency):
    """
    Label windows as still, moving with overlap or moving without overlap.

    Args:
        reference: ECG heart rate per window in BPM.
        intensity: motion intensity per window in g.
        frequency: dominant motion frequency per window in BPM.

    Returns:
        Array of the strings 'still', 'overlap' and 'separate'.
    """
    distance = np.abs(reference[:, np.newaxis]
                      - frequency[:, np.newaxis] * np.array(OVERLAP_MULTIPLES))
    groups = np.where(distance.min(axis=1) <= OVERLAP_TOLERANCE_BPM,
                      'overlap', 'separate')
    return np.where(intensity <= STILL_THRESHOLD_G, 'still', groups)
