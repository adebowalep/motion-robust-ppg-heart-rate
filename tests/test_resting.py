"""Tests for the resting heart rate analysis on synthetic recordings."""
import numpy as np
import pytest

from ppg_hr import resting


def make_dataset(folder, women=8, men=8):
    """Write synthetic recordings in which women rest 10 BPM higher."""
    rng = np.random.RandomState(0)
    rows = ['subject,age,sex']
    for index in range(women + men):
        sex = 'Female' if index < women else 'Male'
        age = '%d-%d' % (40 + 5 * (index % 4), 44 + 5 * (index % 4))
        for session in 'ab':
            name = 'p%03d%s' % (index, session)
            base = 70 if sex == 'Female' else 60
            hr = base + rng.rand(20 * 3600) * 20
            np.savez(str(folder / (name + '.npz')), hr=hr)
            rows.append('%s,%s,%s' % (name, age, sex))
    (folder / 'metadata.csv').write_text('\n'.join(rows) + '\n')
    return str(folder)


def test_resting_heart_rate_is_fifth_percentile():
    hr = np.arange(50, 151, dtype=float)
    assert resting.summarise_recording(hr)['rhr'] == pytest.approx(55)


def test_implausible_samples_are_excluded_from_clean_value():
    hr = np.r_[np.zeros(10), np.full(90, 60.0)]
    summary = resting.summarise_recording(hr)
    assert summary['rhr'] < 30 and summary['rhr_clean'] == 60
    assert summary['implausible'] == pytest.approx(0.1)


def test_participants_are_not_double_counted(tmp_path):
    frame = resting.load_recordings(make_dataset(tmp_path))
    assert len(frame) == 32
    assert len(resting.per_participant(frame)) == 16


def test_known_sex_difference_is_recovered(tmp_path):
    frame = resting.load_recordings(make_dataset(tmp_path))
    result = resting.sex_difference(frame, np.random.RandomState(0),
                                    n_bootstrap=500)
    assert result['difference'] == pytest.approx(10, abs=0.5)
    assert result['ci_low'] > 0


def test_empty_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        resting.load_recordings(str(tmp_path))
