"""Reading recordings in the TROIKA MATLAB layout."""
import glob
import os

import numpy as np
import scipy.io

N_ROWS = 6        # ECG, PPG1, PPG2, accelerometer x, y, z
FIRST_ROW = 2     # The second PPG channel and the accelerometer follow.


def list_recordings(data_dir):
    """
    Find paired signal and reference files.

    Args:
        data_dir: folder containing DATA_<name>.mat and REF_<name>.mat files.

    Returns:
        List of (name, data_path, reference_path), sorted by name.

    Raises:
        FileNotFoundError: if there are no recordings or a reference is missing.
    """
    recordings = []
    for data_path in sorted(glob.glob(os.path.join(data_dir, 'DATA_*.mat'))):
        name = os.path.basename(data_path)[len('DATA_'):-len('.mat')]
        reference_path = os.path.join(data_dir, 'REF_%s.mat' % name)
        if not os.path.isfile(reference_path):
            raise FileNotFoundError('Missing reference file: ' + reference_path)
        recordings.append((name, data_path, reference_path))
    if not recordings:
        raise FileNotFoundError('No DATA_*.mat files found in ' + data_dir)
    return recordings


def load_signals(data_path):
    """
    Load the PPG channel and the three accelerometer axes of one recording.

    Args:
        data_path: .mat file with a 6-row 'sig' matrix.

    Returns:
        Array (4, n_samples): PPG (second channel), accelerometer x, y, z.

    Raises:
        ValueError: if 'sig' does not have the expected six rows.
    """
    signals = scipy.io.loadmat(data_path)['sig']
    if signals.ndim != 2 or signals.shape[0] != N_ROWS:
        raise ValueError('Expected a 6-row signal matrix, got %s.'
                         % (signals.shape,))
    return signals[FIRST_ROW:]


def load_reference(reference_path):
    """
    Load the ground-truth pulse rates of a reference file.

    Args:
        reference_path: (str) filepath to a REF .mat file.

    Returns:
        1-D numpy array of reference BPM, one value per 8 s window (2 s hop).

    Raises:
        ValueError: if the reference is empty or contains non-finite values.
    """
    reference = np.asarray(scipy.io.loadmat(reference_path)['BPM0'], dtype=float).ravel()
    if reference.size == 0 or not np.all(np.isfinite(reference)):
        raise ValueError('Reference BPM must be non-empty and finite.')
    return reference
