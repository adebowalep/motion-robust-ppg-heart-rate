"""PPG-DaLiA loader tests on a synthetic file with the documented structure."""
import pickle

import numpy as np
import pytest

from ppg_hr import ppg_dalia
from ppg_hr.pipeline import estimate_pulse_rate

DURATION_S = 120
HEART_BPM = 90
CADENCE_BPM = 150


def write_subject(folder, name='S1', raw_units=True):
    """Synthetic subject: 60 s sitting still, then 60 s of arm swing."""
    rng = np.random.RandomState(0)
    t_ppg = np.arange(DURATION_S * 64) / 64
    t_acc = np.arange(DURATION_S * 32) / 32
    moving_ppg = (t_ppg >= 60).astype(float)
    ppg = (np.sin(2 * np.pi * HEART_BPM / 60 * t_ppg)
           + 2 * moving_ppg * np.sin(2 * np.pi * CADENCE_BPM / 60 * t_ppg + 1)
           + 0.05 * rng.randn(t_ppg.size))
    swing = (t_acc >= 60) * np.sin(2 * np.pi * CADENCE_BPM / 60 * t_acc)
    acc = np.column_stack([swing, 0.5 * swing, np.ones_like(t_acc)])
    acc = acc + 0.005 * rng.randn(*acc.shape)
    n_windows = (DURATION_S - 8) // 2 + 1
    content = {
        'signal': {'wrist': {'BVP': ppg[:, np.newaxis],
                             'ACC': acc * 64 if raw_units else acc}},
        'label': np.full(n_windows, float(HEART_BPM)),
        'activity': np.repeat([1, 7], 60 * 4),
    }
    (folder / name).mkdir()
    path = folder / name / (name + '.pkl')
    with open(path, 'wb') as handle:
        pickle.dump(content, handle)
    return str(path)


def test_frozen_parameters_keep_physical_units():
    parameters = ppg_dalia.frozen_parameters()
    assert parameters == {'fs': 64.0, 'anc_lags': 2, 'fft_length': 4096}
    assert abs(parameters['anc_lags'] / 64 - 4 / 125) < 1 / 64
    assert abs(64 / 4096 * 60 - 125 / 8192 * 60) < 0.05


@pytest.mark.parametrize('raw_units', [True, False])
def test_load_subject_aligns_rates_units_and_windows(tmp_path, raw_units):
    data = ppg_dalia.load_subject(write_subject(tmp_path, raw_units=raw_units))
    assert data['signals'].shape == (4, DURATION_S * 64)
    assert np.median(np.linalg.norm(data['signals'][1:], axis=0)) < 2
    assert len(data['activity']) == len(data['reference']) == 57
    assert data['activity'][0] == 1 and data['activity'][-1] == 7


def test_motion_groups(tmp_path):
    data = ppg_dalia.load_subject(write_subject(tmp_path))
    intensity, frequency = ppg_dalia.motion_descriptors(data['signals'])
    groups = ppg_dalia.overlap_groups(data['reference'], intensity, frequency)
    assert groups[5] == 'still' and groups[-5] == 'separate'
    assert frequency[-5] == pytest.approx(CADENCE_BPM, abs=2)


def test_overlap_includes_half_and_double_cadence():
    reference = np.array([150.0, 75.0, 160.0, 110.0])
    frequency = np.array([150.0, 150.0, 80.0, 150.0])
    groups = ppg_dalia.overlap_groups(reference, np.ones(4), frequency)
    assert groups.tolist() == ['overlap', 'overlap', 'overlap', 'separate']


def test_estimator_runs_at_64_hz(tmp_path):
    data = ppg_dalia.load_subject(write_subject(tmp_path))
    estimates, confidence = estimate_pulse_rate(
        *data['signals'], **ppg_dalia.frozen_parameters())
    assert len(estimates) == len(confidence) == 57
    assert np.abs(estimates - HEART_BPM).mean() < 3


def test_subjects_are_sorted_numerically(tmp_path):
    for name in ('S10', 'S2'):
        write_subject(tmp_path, name)
    assert [s for s, _ in ppg_dalia.list_subjects(str(tmp_path))] == ['S2', 'S10']


def test_bad_inputs_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        ppg_dalia.list_subjects(str(tmp_path))
    path = tmp_path / 'S1.pkl'
    with open(path, 'wb') as handle:
        pickle.dump({'signal': {}}, handle)
    with pytest.raises(ValueError):
        ppg_dalia.load_subject(str(path))
