"""Interactive demo.  Run from the repository root:

    streamlit run app/streamlit_app.py
"""
import os
import sys

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), 'src'))

from ppg_hr import demo  # noqa: E402

BLUE, ORANGE, GREY = '#2a78d6', '#eb6834', '#8a8880'
EXAMPLES = {
    'Running, rates well apart': (100, 165),
    'Hard case: arm swing equals heart rate': (150, 150),
    'Arm swing at half the heart rate': (160, 80),
}

st.set_page_config(page_title='Motion-robust heart rate', layout='wide')


@st.cache_data(max_entries=20, show_spinner='Analysing...')
def run_simulation(heart, cadence, motion, noise, duration, change):
    """Simulate and analyse (cached by the slider values)."""
    fs = 125.0
    signals, truth = demo.simulate_recording(
        heart, cadence, motion, noise, duration, change, fs)
    return demo.analyse(signals, fs), demo.window_truth(truth, fs)


def heart_rate_chart(result, truth):
    """Estimate (and truth, if known) over time."""
    frame = pd.DataFrame({'time': result['window_end'], 'Estimate': result['bpm']})
    if truth is not None:
        frame['True value'] = truth
    long = frame.melt('time', var_name='series', value_name='bpm')
    colours = alt.Scale(domain=['Estimate', 'True value'], range=[ORANGE, GREY])
    # Keep at least 10 BPM of margin so that tiny errors do not look large.
    limits = [float(long.bpm.min()) - 10, float(long.bpm.max()) + 10]
    return alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=alt.X('time', title='Window end (s)'),
        y=alt.Y('bpm', title='Beats per minute', scale=alt.Scale(domain=limits)),
        color=alt.Color('series', title=None, scale=colours),
        tooltip=['time', 'series', alt.Tooltip('bpm', format='.1f')],
    ).properties(height=300).interactive(bind_y=False)


def confidence_chart(result):
    """Confidence over time."""
    frame = pd.DataFrame({'time': result['window_end'],
                          'confidence': result['confidence']})
    return alt.Chart(frame).mark_line(strokeWidth=2, color=BLUE).encode(
        x=alt.X('time', title='Window end (s)'),
        y=alt.Y('confidence', title='Confidence', scale=alt.Scale(domain=[0, 1])),
        tooltip=['time', alt.Tooltip('confidence', format='.2f')],
    ).properties(height=160)


def spectrum_chart(frequency, power, title, markers):
    """One normalised spectrum with vertical marker lines."""
    peak = power.max()
    frame = pd.DataFrame({'bpm': frequency,
                          'power': power / peak if peak > 0 else power})
    chart = alt.Chart(frame).mark_line(strokeWidth=2, color=BLUE).encode(
        x=alt.X('bpm', title='Frequency (beats per minute)'),
        y=alt.Y('power', title=None, axis=None),
        tooltip=[alt.Tooltip('bpm', format='.0f'),
                 alt.Tooltip('power', format='.2f')])
    if markers:
        lines = pd.DataFrame(markers, columns=['bpm', 'marker'])
        colours = alt.Scale(domain=['Estimate', 'True value'], range=[ORANGE, GREY])
        chart += alt.Chart(lines).mark_rule(strokeDash=[5, 4], strokeWidth=2).encode(
            x='bpm', color=alt.Color('marker', title=None, scale=colours),
            tooltip=['marker', alt.Tooltip('bpm', format='.1f')])
    return chart.properties(height=150, title=title)


def show(result, truth=None):
    """Render all outputs for one analysed recording."""
    columns = st.columns(3)
    columns[0].metric('Median heart rate', '%.0f BPM' % np.median(result['bpm']))
    columns[1].metric('Median confidence', '%.2f' % np.median(result['confidence']))
    if truth is not None:
        columns[2].metric('Mean absolute error',
                          '%.1f BPM' % np.abs(result['bpm'] - truth).mean())
    else:
        columns[2].metric('Estimates', str(result['bpm'].size))
    st.altair_chart(heart_rate_chart(result, truth), use_container_width=True)
    st.altair_chart(confidence_chart(result), use_container_width=True)

    st.subheader('Inside one window')
    last = result['bpm'].size - 1
    index = 0
    if last > 0:
        index = st.slider('Window', 0, last, last // 2,
                          help='Each window covers 8 seconds; windows start 2 s apart.')
    markers = [(float(result['bpm'][index]), 'Estimate')]
    if truth is not None:
        markers.append((float(truth[index]), 'True value'))
    for key, title in [('raw', 'Wrist PPG before cancellation'),
                       ('motion', 'Accelerometer'),
                       ('cleaned', 'PPG after noise cancellation')]:
        st.altair_chart(spectrum_chart(result['frequency'], result[key][index],
                                       title, markers), use_container_width=True)
    table = pd.DataFrame({'window_end_s': result['window_end'],
                          'bpm': result['bpm'].round(2),
                          'confidence': result['confidence'].round(4)})
    st.download_button('Download estimates (CSV)', table.to_csv(index=False),
                       'heart_rate_estimates.csv', 'text/csv')


def simulator_tab():
    """Controls and results for synthetic recordings."""
    st.caption('A simplified synthetic signal. It shows how the method behaves; '
               'it is not evidence of accuracy on real people.')
    example = st.selectbox('Scenario', list(EXAMPLES))
    heart_default, cadence_default = EXAMPLES[example]
    if example.startswith('Hard case'):
        st.info('Known weakness: cancelling the arm swing also removes the pulse. '
                'The estimate can lock on to a wrong frequency, and confidence '
                'may recover while it is still wrong.')
    left, middle, right = st.columns(3)
    heart = left.slider('Heart rate (BPM)', 50, 200, heart_default, key='h' + example)
    change = left.slider('Heart rate change over recording (BPM)', -40, 40, 0)
    cadence = middle.slider('Arm swing rate (per minute)', 50, 220, cadence_default,
                            key='c' + example)
    motion = middle.slider('Motion strength (relative to pulse)', 0.0, 5.0, 2.0, 0.1)
    noise = right.slider('Noise', 0.0, 2.0, 0.2, 0.05)
    duration = right.slider('Duration (s)', 30, 180, 90, 10)
    show(*run_simulation(heart, cadence, motion, noise, duration, change))


def upload_tab():
    """Controls and results for an uploaded CSV."""
    st.write('CSV with columns **ppg, acc_x, acc_y, acc_z**, one row per sample, '
             'at least 8 seconds long.')
    st.caption('The file is processed in memory and not saved by this app. If the '
               'app is hosted online, the file is sent to that server: do not '
               'upload identifiable health data.')
    fs = st.number_input('Sampling rate (Hz)', demo.MIN_RATE_HZ, demo.MAX_RATE_HZ, 125.0)
    template, _ = demo.simulate_recording(duration_s=30)
    st.download_button(
        'Download an example CSV (synthetic, 125 Hz)',
        pd.DataFrame(template.T, columns=demo.COLUMNS).to_csv(index=False),
        'example_recording.csv', 'text/csv')
    uploaded = st.file_uploader('Recording', type='csv')
    if uploaded is None:
        return
    try:
        signals = demo.read_csv(uploaded, fs)
    except ValueError as error:
        st.error(str(error))
        return
    show(demo.analyse(signals, fs))


st.title('Heart rate from wrist PPG during movement')
st.warning('Research demonstration only. Not a medical device; do not use it for '
           'diagnosis or health decisions.')
mode = st.radio('Input', ['Simulator', 'Upload a recording'], horizontal=True,
                label_visibility='collapsed')
if mode == 'Simulator':
    simulator_tab()
else:
    upload_tab()
st.caption('An estimate is produced even when there is no usable pulse; '
           'check the confidence. Confidence ranks estimates and is not a probability.')
