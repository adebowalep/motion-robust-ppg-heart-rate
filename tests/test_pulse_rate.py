"""Tests on synthetic signals; dataset tests run only if data/troika exists."""
import inspect
import os

import numpy as np
import pytest
import scipy.io

from ppg_hr import evaluation, io, motion, pipeline, preprocessing, tracking
from ppg_hr import config

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), 'data', 'troika')

FS = config.SAMPLING_RATE_HZ
DURATION_S = 60
TOLERANCE_BPM = 2.0
HAS_DATA = os.path.isdir(DATA_DIR)


def tone(bpm, amplitude=1.0, phase=0.0, duration=DURATION_S):
    """Sinusoid whose frequency is given in beats per minute."""
    time = np.arange(int(duration * FS)) / FS
    return amplitude * np.sin(2 * np.pi * bpm / 60.0 * time + phase)


def noise(seed, amplitude=0.05, duration=DURATION_S):
    """Reproducible white noise."""
    return amplitude * np.random.RandomState(seed).randn(int(duration * FS))


def quiet_accelerometer():
    """Three channels of weak noise (a still wrist)."""
    return [noise(seed, 0.01) for seed in (1, 2, 3)]


def test_frequency_to_bpm_conversion():
    window = tone(90, duration=8)[np.newaxis, :]
    bpm, power = preprocessing.power_spectrum(window)
    assert abs(bpm[np.argmax(power[0])] - 1.5 * 60) < 1.0
    assert bpm.min() >= config.MIN_BPM and bpm.max() <= config.MAX_BPM


@pytest.mark.parametrize('bpm, passes', [(10, False), (60, True), (150, True),
                                         (200, True), (900, False)])
def test_bandpass_filter(bpm, passes):
    filtered = preprocessing.bandpass_filter(tone(bpm) + 5.0)
    gain = np.std(filtered[5 * int(FS):-5 * int(FS)]) / np.std(tone(bpm))
    assert (gain > 0.7) if passes else (gain < 0.1)
    assert abs(filtered.mean()) < 0.05  # DC offset removed


@pytest.mark.parametrize('bpm', [50, 90, 140, 200])
def test_synthetic_pulse(bpm):
    estimates, confidence = pipeline.estimate_pulse_rate(tone(bpm) + noise(0),
                                                    *quiet_accelerometer())
    assert np.all(np.abs(estimates - bpm) < TOLERANCE_BPM)
    assert np.median(confidence) > 0.5


def test_stronger_motion_peak_is_rejected():
    heart, cadence = 90, 150
    ppg = tone(heart) + tone(cadence, 2.5, 0.7) + noise(0)
    acc = [tone(cadence, 1.0, p) + noise(i, 0.01)
           for i, p in enumerate((0.0, 1.1, 2.3), start=1)]
    estimates, _ = pipeline.estimate_pulse_rate(ppg, *acc)
    assert np.all(np.abs(estimates - heart) < TOLERANCE_BPM)


def test_noisy_signal_gets_lower_confidence():
    clean = pipeline.estimate_pulse_rate(
        tone(90) + noise(0), *quiet_accelerometer())
    noisy = pipeline.estimate_pulse_rate(tone(90, 0.1) + noise(0, 1.0),
                                    *quiet_accelerometer())
    assert np.median(clean[1]) > np.median(noisy[1])


def test_each_accelerometer_axis_is_used():
    ppg = tone(90) + tone(150, 2.5) + noise(0)
    still = quiet_accelerometer()
    for axis in range(3):
        acc = list(still)
        acc[axis] = tone(150, 1.0, 0.4) + noise(7, 0.01)
        estimates, _ = pipeline.estimate_pulse_rate(ppg, *acc)
        assert np.all(np.abs(estimates - 90) < TOLERANCE_BPM), axis


def test_motion_cancellation_with_zero_accelerometer():
    zeros = np.zeros(int(DURATION_S * FS))
    estimates, _ = pipeline.estimate_pulse_rate(tone(75), zeros, zeros, zeros)
    assert np.all(np.abs(estimates - 75) < TOLERANCE_BPM)


def test_window_spacing_and_output_lengths():
    estimates, confidence = pipeline.estimate_pulse_rate(tone(90),
                                                    *quiet_accelerometer())
    expected = int((DURATION_S - config.WINDOW_SECONDS) / config.HOP_SECONDS) + 1
    assert config.HOP_SECONDS <= 2.0
    assert len(estimates) == len(confidence) == expected
    ramp = np.arange(DURATION_S * int(FS), dtype=float)
    starts = preprocessing.segment_signal(ramp)[:, 0]
    assert np.all(np.diff(starts) == 2 * FS)


def test_output_ranges_on_pure_noise():
    channels = [noise(seed, 1.0) for seed in range(4)]
    estimates, confidence = pipeline.estimate_pulse_rate(*channels)
    assert np.all((estimates >= config.MIN_BPM) & (estimates <= config.MAX_BPM))
    assert np.all((confidence >= 0) & (confidence <= 1))
    assert np.all(np.isfinite(estimates))


def test_flat_signal_has_zero_spectral_support():
    zeros = np.zeros(int(DURATION_S * FS))
    _, confidence = pipeline.estimate_pulse_rate(zeros, zeros, zeros, zeros)
    assert np.all(confidence == 0)


@pytest.mark.parametrize('bad', ['empty', 'short', 'nan', 'unequal', '2d'])
def test_invalid_input_raises(bad):
    good = tone(90)
    ppg = {'empty': np.array([]), 'short': good[:100],
           'nan': np.where(np.arange(good.size) == 5, np.nan, good),
           'unequal': good[:-1], '2d': good.reshape(2, -1)}[bad]
    others = [ppg] * 3 if bad in ('empty', 'short') else [good] * 3
    with pytest.raises(ValueError):
        pipeline.estimate_pulse_rate(ppg, *others)


def test_missing_data_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        io.list_recordings(str(tmp_path))
    scipy.io.savemat(str(tmp_path / 'DATA_a.mat'), {'sig': np.zeros((6, 10))})
    with pytest.raises(FileNotFoundError):
        io.list_recordings(str(tmp_path))


def test_reference_alignment():
    errors, confidence = evaluation.pair_with_reference(
        np.array([60.0, 70.0, 80.0]), np.array([0.1, 0.2, 0.3]),
        np.array([61.0, 68.0, 80.0]))
    assert errors.tolist() == [-1.0, 2.0, 0.0]
    assert confidence.tolist() == [0.1, 0.2, 0.3]
    with pytest.warns(UserWarning):
        errors, confidence = evaluation.pair_with_reference(
            np.ones(4), np.ones(4), np.zeros(3))
    assert len(errors) == len(confidence) == 3


def test_reference_is_not_used_for_inference(tmp_path):
    channels = [tone(90) + noise(0)] + quiet_accelerometer()
    signal = np.vstack([noise(8), noise(9)] + channels)
    data_file = str(tmp_path / 'data.mat')
    scipy.io.savemat(data_file, {'sig': signal})
    outputs = []
    for value in (50.0, 180.0):
        ref_file = str(tmp_path / ('ref%d.mat' % value))
        scipy.io.savemat(ref_file, {'BPM0': np.full((27, 1), value)})
        errors, confidence = evaluation.score_recording(data_file, ref_file)
        outputs.append((errors + value, confidence))
    assert np.allclose(outputs[0][0], outputs[1][0])
    assert np.array_equal(outputs[0][1], outputs[1][1])


def test_second_ppg_channel_is_selected(tmp_path):
    signal = np.arange(6)[:, np.newaxis] * np.ones((6, 10))
    path = str(tmp_path / 'sig.mat')
    scipy.io.savemat(path, {'sig': signal})
    assert io.load_signals(path)[:, 0].tolist() == [2, 3, 4, 5]


def test_wrong_signal_layout_raises(tmp_path):
    path = str(tmp_path / 'sig.mat')
    scipy.io.savemat(path, {'sig': np.zeros((5, 10))})
    with pytest.raises(ValueError):
        io.load_signals(path)


def test_mae_at_90_percent_availability():
    errors = np.array([-1.0] * 9 + [100.0])
    confidence = np.arange(10, 0, -1, dtype=float)
    assert evaluation.mae_at_availability(errors, confidence) == 1.0


def test_availability_keeps_ties():
    errors = np.array([2.0, 4.0, 6.0])
    assert evaluation.mae_at_availability(errors, np.ones(3)) == 4.0


def test_error_versus_availability_is_monotone_for_perfect_ranking():
    errors = np.linspace(0, 20, 200)
    curve = [evaluation.mae_at_availability(errors, -errors, a)
             for a in range(1, 101)]
    assert np.all(np.diff(curve) >= -1e-9)
    assert curve[-1] == pytest.approx(errors.mean())


def test_every_function_has_a_docstring():
    for module in (evaluation, io, motion, pipeline, preprocessing, tracking):
        assert module.__doc__
        for _, function in inspect.getmembers(module, inspect.isfunction):
            assert function.__doc__, function.__name__


@pytest.mark.skipif(not HAS_DATA, reason='data/troika not present')
def test_dataset_performance_does_not_regress():
    errors, confidence, per_recording = evaluation.evaluate_dataset(DATA_DIR)
    assert len(per_recording) == 12
    assert len(errors) == len(confidence) == 1726
    assert evaluation.mae_at_availability(errors, confidence) < 2.0
