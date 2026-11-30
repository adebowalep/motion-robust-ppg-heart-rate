"""Tests for the demo logic and, if Streamlit is installed, the app itself."""
import io
import os

import numpy as np
import pandas as pd
import pytest

from ppg_hr import demo

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   'app', 'streamlit_app.py')


def as_csv(signals, columns=None):
    frame = pd.DataFrame(signals.T, columns=columns or demo.COLUMNS)
    return io.StringIO(frame.to_csv(index=False))


@pytest.mark.parametrize('fs, lags, length', [(125, 4, 8192), (64, 2, 4096),
                                              (32, 1, 2048)])
def test_parameters_follow_sampling_rate(fs, lags, length):
    assert demo.parameters_for(fs) == {'fs': float(fs), 'anc_lags': lags,
                                       'fft_length': length}


@pytest.mark.parametrize('fs', [64.0, 125.0])
def test_simulated_pulse_is_recovered(fs):
    signals, truth = demo.simulate_recording(100, 165, fs=fs)
    result = demo.analyse(signals, fs)
    error = np.abs(result['bpm'] - demo.window_truth(truth, fs))
    assert error.mean() < 3
    assert result['cleaned'].shape == result['raw'].shape == result['motion'].shape
    assert len(result['window_end']) == len(result['bpm'])


def test_matching_cadence_lowers_confidence():
    apart = demo.analyse(demo.simulate_recording(150, 100)[0], 125.0)
    equal = demo.analyse(demo.simulate_recording(150, 150)[0], 125.0)
    later = slice(20, None)
    assert equal['confidence'][later].mean() < apart['confidence'][later].mean()


def test_csv_round_trip_with_reordered_columns():
    signals, _ = demo.simulate_recording(duration_s=10)
    order = ['ACC_Z', 'PPG', 'acc_x', 'Acc_Y']
    loaded = demo.read_csv(as_csv(signals[[3, 0, 1, 2]], order), 125.0)
    assert np.allclose(loaded, signals)


@pytest.mark.parametrize('content, message', [
    ('', 'could not be read'),
    ('a,b\n1,2\n', 'Missing columns'),
    ('ppg,acc_x,acc_y,acc_z\n1,2,3,hello\n', 'numbers only'),
    ('ppg,acc_x,acc_y,acc_z\n1,2,3,4\n', 'shorter than'),
])
def test_bad_csv_gives_clear_message(content, message):
    with pytest.raises(ValueError, match=message):
        demo.read_csv(io.StringIO(content), 125.0)


def test_limits_are_enforced(monkeypatch):
    with pytest.raises(ValueError, match='Sampling rate'):
        demo.read_csv(io.StringIO('ppg\n1\n'), 5.0)
    monkeypatch.setattr(demo, 'MAX_MINUTES', 0.1)
    signals, _ = demo.simulate_recording(duration_s=10)
    with pytest.raises(ValueError, match='at most'):
        demo.read_csv(as_csv(signals), 125.0)


def test_app_runs_in_both_modes():
    testing = pytest.importorskip('streamlit.testing.v1')
    app = testing.AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert [m.label for m in app.metric][-1] == 'Mean absolute error'
    app.selectbox[0].set_value('Hard case: arm swing equals heart rate').run()
    assert not app.exception
    app.radio[0].set_value('Upload a recording').run()
    assert not app.exception and not app.error
