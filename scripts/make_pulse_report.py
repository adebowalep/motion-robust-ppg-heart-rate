"""Evaluate the estimator and regenerate its results and figures.

Run from the repository root:  python scripts/make_pulse_report.py
Writes results/pulse_rate.json and docs/images/*.png.
"""
import json
import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ppg_hr.config import (ANC_LAGS, HOP_SECONDS, SAMPLING_RATE_HZ,  # noqa: E402
                           WINDOW_SECONDS)
from ppg_hr.evaluation import (mae_at_availability, pair_with_reference,  # noqa: E402
                               summarise_errors)
from ppg_hr.io import list_recordings, load_reference, load_signals  # noqa: E402
from ppg_hr.motion import lag_matrix, remove_motion_artifacts  # noqa: E402
from ppg_hr.pipeline import estimate_pulse_rate  # noqa: E402
from ppg_hr.preprocessing import (bandpass_filter, power_spectrum,  # noqa: E402
                                  segment_signal)

DATA_DIR = os.path.join('data', 'troika')
IMAGE_DIR = os.path.join('docs', 'images')
BLUE, ORANGE, INK, MUTED = '#2a78d6', '#eb6834', '#1a1a19', '#8a8880'
SPECTRUM_EXAMPLE = ('12_TYPE02', 50)
TRACKING_EXAMPLES = ('12_TYPE02', '04_TYPE01', '10_TYPE02')
# Nominal treadmill protocol: segment end time in seconds.
SCHEDULE = [(30, 'rest (start)'), (90, 'slower run'), (150, 'faster run'),
            (210, 'slower run'), (270, 'faster run'), (np.inf, 'rest (end)')]

plt.rcParams.update({'figure.dpi': 130, 'savefig.bbox': 'tight',
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': MUTED, 'axes.titlesize': 11,
                     'axes.titlelocation': 'left', 'text.color': INK,
                     'axes.labelcolor': INK, 'legend.frameon': False,
                     'lines.linewidth': 2})


def save(figure, name):
    """Save a figure into the documentation image folder."""
    figure.savefig(os.path.join(IMAGE_DIR, name))
    plt.close(figure)


def spectra(signals):
    """Return frequencies and raw, accelerometer and cleaned spectra."""
    filtered = bandpass_filter(signals)
    windows = segment_signal(filtered)
    references = segment_signal(lag_matrix(filtered[1:], ANC_LAGS))
    bpm, raw = power_spectrum(windows[0])
    cleaned = power_spectrum(remove_motion_artifacts(windows[0], references))[1]
    motion = power_spectrum(windows[1:])[1].sum(axis=0)
    return bpm, raw, motion, cleaned


def plot_spectrum_example(record):
    """One window before and after noise cancellation."""
    name, index = SPECTRUM_EXAMPLE
    bpm, raw, motion, cleaned = record[name]['spectra']
    figure, axes = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True)
    titles = ['Wrist PPG: motion peaks dominate',
              'Accelerometer: arm swing frequencies',
              'PPG after noise cancellation: the pulse remains']
    for axis, spectrum, title in zip(axes, [raw, motion, cleaned], titles):
        axis.plot(bpm, spectrum[index] / spectrum[index].max(), color=BLUE)
        axis.axvline(record[name]['reference'][index], color=INK, ls='--', lw=1.2,
                     label='ECG reference')
        axis.set_title(title)
        axis.set_yticks([])
    axes[0].legend(loc='upper right')
    axes[-1].set_xlabel('Frequency (beats per minute)')
    figure.tight_layout()
    save(figure, 'noise_cancellation.png')


def plot_tracking(record):
    """Estimated and reference heart rate over time."""
    figure, axes = plt.subplots(len(TRACKING_EXAMPLES), 1, figsize=(9, 7))
    for axis, name in zip(axes, TRACKING_EXAMPLES):
        item = record[name]
        end = WINDOW_SECONDS + HOP_SECONDS * np.arange(item['errors'].size)
        axis.plot(end, item['reference'], color=INK, lw=1.4, label='ECG reference')
        axis.plot(end, item['estimates'], color=ORANGE, label='estimate')
        axis.set_title('Recording %s: mean absolute error %.1f BPM'
                       % (name, np.abs(item['errors']).mean()))
        axis.set_ylabel('BPM')
    axes[0].legend(loc='lower right')
    axes[-1].set_xlabel('Time (s)')
    figure.tight_layout()
    save(figure, 'tracking.png')


def plot_availability(errors, confidence):
    """Error against the share of estimates kept."""
    availability = np.arange(1, 101)
    curve = [mae_at_availability(errors, confidence, a) for a in availability]
    absolute = np.sort(np.abs(errors))
    oracle = [absolute[:max(1, int(round(a / 100 * absolute.size)))].mean()
              for a in availability]
    figure, axis = plt.subplots(figsize=(9, 4.5))
    axis.plot(availability, curve, color=BLUE, label='ranked by confidence')
    axis.plot(availability, oracle, color=ORANGE, ls='--',
              label='best possible ranking (needs the reference)')
    axis.axhline(absolute.mean(), color=MUTED, ls=':', label='random ranking')
    axis.plot(90, curve[89], 'o', color=BLUE, ms=8)
    axis.annotate('%.2f BPM at 90%%' % curve[89], (90, curve[89]),
                  textcoords='offset points', xytext=(-95, 6))
    axis.set(xlabel='Share of estimates kept (%)', ylabel='Mean absolute error (BPM)',
             ylim=(0, None), title='Discarding low-confidence estimates lowers error')
    axis.legend(loc='lower right')
    save(figure, 'error_vs_availability.png')
    return [float(v) for v in curve]


def plot_deciles(errors, confidence):
    """Error in ten equal-sized confidence groups."""
    groups = np.array_split(np.argsort(confidence, kind='mergesort'), 10)
    mae = [float(np.abs(errors[g]).mean()) for g in groups]
    figure, axis = plt.subplots(figsize=(9, 3.8))
    bars = axis.bar(np.arange(1, 11), mae, color=BLUE, width=0.7)
    axis.bar_label(bars, fmt='%.1f', padding=2, fontsize=9)
    axis.set(xlabel='Confidence group (1 = lowest, 10 = highest)',
             ylabel='Mean absolute error (BPM)', xticks=np.arange(1, 11),
             title='Higher confidence means lower error')
    save(figure, 'confidence_groups.png')
    return mae


def activity_table(record):
    """Error by treadmill segment, labelled from the nominal protocol."""
    errors, labels = [], []
    for item in record.values():
        centres = WINDOW_SECONDS / 2 + HOP_SECONDS * np.arange(item['errors'].size)
        labels += [next(label for end, label in SCHEDULE if c < end) for c in centres]
        errors.append(item['errors'])
    errors, labels = np.hstack(errors), np.array(labels)
    return {label: {'windows': int((labels == label).sum()),
                    'mae': float(np.abs(errors[labels == label]).mean())}
            for label in ['rest (start)', 'slower run', 'faster run', 'rest (end)']}


def main():
    """Run the evaluation and write all outputs."""
    os.makedirs(IMAGE_DIR, exist_ok=True)
    os.makedirs('results', exist_ok=True)
    record, seconds, duration = {}, 0.0, 0.0
    for name, data_path, reference_path in list_recordings(DATA_DIR):
        signals = load_signals(data_path)
        started = time.time()
        estimates, confidence = estimate_pulse_rate(*signals)
        seconds += time.time() - started
        duration += signals.shape[1] / SAMPLING_RATE_HZ
        reference = load_reference(reference_path)
        errors, confidence = pair_with_reference(estimates, confidence, reference)
        record[name] = {'estimates': estimates, 'reference': reference,
                        'errors': errors, 'confidence': confidence,
                        'spectra': spectra(signals)}
    errors = np.hstack([r['errors'] for r in record.values()])
    confidence = np.hstack([r['confidence'] for r in record.values()])

    plot_spectrum_example(record)
    plot_tracking(record)
    report = {
        'dataset': {'recordings': len(record),
                    'subjects': len({n.split('_')[0] for n in record}),
                    'windows': int(errors.size), 'seconds': duration},
        'mae_at_90_availability': mae_at_availability(errors, confidence),
        'overall': summarise_errors(errors),
        'per_recording': {
            n: dict(summarise_errors(r['errors']),
                    mae_at_90=mae_at_availability(r['errors'], r['confidence']))
            for n, r in record.items()},
        'by_activity': activity_table(record),
        'confidence_group_mae': plot_deciles(errors, confidence),
        'availability_curve_mae': plot_availability(errors, confidence),
        'speed_times_real_time': duration / seconds,
    }
    with open(os.path.join('results', 'pulse_rate.json'), 'w') as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({k: report[k] for k in ['dataset', 'mae_at_90_availability',
                                             'overall', 'by_activity']}, indent=2))


if __name__ == '__main__':
    main()
