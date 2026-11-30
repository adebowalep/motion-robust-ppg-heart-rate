"""Frozen evaluation on PPG-DaLiA, as specified in docs/protocol_ppg_dalia.md.

Run from the repository root:  python scripts/evaluate_ppg_dalia.py
Writes results/ppg_dalia.json and docs/images/ppg_dalia_*.png.
Only load dataset files downloaded from the official source.
"""
import argparse
import json
import os
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ppg_hr import ppg_dalia  # noqa: E402
from ppg_hr.evaluation import (mae_at_availability, pair_with_reference,  # noqa: E402
                               summarise_errors)
from ppg_hr.pipeline import estimate_pulse_rate  # noqa: E402

FROZEN_COMMIT = '4da0b46'
METHOD_FILES = ['src/ppg_hr/%s.py' % name for name in
                ('preprocessing', 'motion', 'tracking', 'pipeline', 'config')]
VARIANTS = {
    'frozen': {},
    'no noise cancellation': {'anc_lags': None, 'motion_suppression': 0.9},
    'no tracking': {'transition_std_bpm': 1e4, 'reset_prob': 1.0},
}
N_BOOTSTRAP = 10000
SEED = 0
BLUE = '#2a78d6'


def method_changed():
    """True or False if git can compare with the frozen commit, else None."""
    command = ['git', 'diff', '--quiet', FROZEN_COMMIT, '--'] + METHOD_FILES
    code = subprocess.run(command, capture_output=True).returncode
    return {0: False, 1: True}.get(code)


def bootstrap_interval(values, rng):
    """95% percentile interval of the mean, resampling subjects."""
    values = np.asarray(values)
    draws = rng.randint(values.size, size=(N_BOOTSTRAP, values.size))
    return [float(v) for v in
            np.percentile(values[draws].mean(axis=1), [2.5, 97.5])]


def evaluate(subjects):
    """Score every variant and describe every window."""
    runs = {name: [] for name in VARIANTS}
    windows = []
    for subject, path in subjects:
        data = ppg_dalia.load_subject(path)
        intensity, frequency = ppg_dalia.motion_descriptors(data['signals'])
        for name, changes in VARIANTS.items():
            parameters = dict(ppg_dalia.frozen_parameters(), **changes)
            estimates, confidence = estimate_pulse_rate(*data['signals'],
                                                        **parameters)
            runs[name].append(pair_with_reference(estimates, confidence,
                                                  data['reference']))
        n = runs['frozen'][-1][0].size
        windows.append({
            'subject': subject,
            'activity': data['activity'][:n],
            'group': ppg_dalia.overlap_groups(
                data['reference'][:n], intensity[:n], frequency[:n])})
        print('%s: %d windows, MAE %.2f BPM'
              % (subject, n, np.abs(runs['frozen'][-1][0]).mean()))
    return runs, windows


def build_report(runs, windows):
    """Assemble the protocol's outcomes."""
    rng = np.random.RandomState(SEED)
    report = {'frozen_commit': FROZEN_COMMIT,
              'method_changed_since_freeze': method_changed(),
              'parameters': ppg_dalia.frozen_parameters(),
              'subjects': [w['subject'] for w in windows], 'variants': {}}
    for name, results in runs.items():
        errors = np.hstack([e for e, _ in results])
        confidence = np.hstack([c for _, c in results])
        per_subject = [float(np.abs(e).mean()) for e, _ in results]
        report['variants'][name] = {
            'mae_at_90_availability': mae_at_availability(errors, confidence),
            'pooled': summarise_errors(errors),
            'subject_mae_mean': float(np.mean(per_subject)),
            'subject_mae_sd': float(np.std(per_subject, ddof=1))
            if len(per_subject) > 1 else None,
            'subject_mae_ci': bootstrap_interval(per_subject, rng),
            'per_subject': dict(zip(report['subjects'], per_subject))}

    errors = np.hstack([e for e, _ in runs['frozen']])
    confidence = np.hstack([c for _, c in runs['frozen']])
    activity = np.hstack([w['activity'] for w in windows])
    group = np.hstack([w['group'] for w in windows])
    report['by_activity'] = {
        ppg_dalia.ACTIVITIES.get(code, str(code)):
        summarise_errors(errors[activity == code])
        for code in np.unique(activity)}
    report['by_motion_group'] = {
        str(label): summarise_errors(errors[group == label])
        for label in np.unique(group)}
    differences = []
    for (subject_errors, _), item in zip(runs['frozen'], windows):
        overlap = item['group'] == 'overlap'
        separate = item['group'] == 'separate'
        if overlap.any() and separate.any():
            differences.append(np.abs(subject_errors[overlap]).mean()
                               - np.abs(subject_errors[separate]).mean())
    report['overlap_minus_separate'] = {
        'subjects': len(differences),
        'mean_bpm': float(np.mean(differences)) if differences else None,
        'ci': bootstrap_interval(differences, rng) if differences else None}
    report['availability_curve_mae'] = [
        mae_at_availability(errors, confidence, a) for a in range(1, 101)]
    return report


def plot(report, image_dir):
    """Bar charts by activity and motion group, and the availability curve."""
    for key, name, title in [
            ('by_activity', 'ppg_dalia_activity', 'Error by activity'),
            ('by_motion_group', 'ppg_dalia_motion', 'Error by motion group')]:
        items = sorted(report[key].items(), key=lambda kv: kv[1]['mae'])
        figure, axis = plt.subplots(figsize=(9, 0.45 * len(items) + 1.5))
        bars = axis.barh([k for k, _ in items], [v['mae'] for _, v in items],
                         color=BLUE)
        axis.bar_label(bars, fmt='%.1f', padding=3)
        axis.set(xlabel='Mean absolute error (BPM)')
        axis.set_title(title + ' (PPG-DaLiA, frozen method)', loc='left')
        axis.spines[['top', 'right']].set_visible(False)
        figure.savefig(os.path.join(image_dir, name + '.png'),
                       dpi=130, bbox_inches='tight')
        plt.close(figure)
    figure, axis = plt.subplots(figsize=(9, 4))
    axis.plot(range(1, 101), report['availability_curve_mae'], color=BLUE, lw=2)
    axis.set(xlabel='Share of estimates kept (%)',
             ylabel='Mean absolute error (BPM)', ylim=(0, None))
    axis.set_title('Error against availability (PPG-DaLiA)', loc='left')
    axis.spines[['top', 'right']].set_visible(False)
    figure.savefig(os.path.join(image_dir, 'ppg_dalia_availability.png'),
                   dpi=130, bbox_inches='tight')
    plt.close(figure)


def main(argv=None):
    """Run the evaluation and write results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default=os.path.join('data', 'ppg_dalia'))
    parser.add_argument('--output', default=os.path.join('results', 'ppg_dalia.json'))
    parser.add_argument('--image-dir', default=os.path.join('docs', 'images'))
    arguments = parser.parse_args(argv)
    subjects = ppg_dalia.list_subjects(arguments.data_dir)
    if method_changed():
        print('WARNING: method files differ from the frozen commit; '
              'record this under Deviations in the protocol.')
    report = build_report(*evaluate(subjects))
    os.makedirs(arguments.image_dir, exist_ok=True)
    os.makedirs(os.path.dirname(arguments.output) or '.', exist_ok=True)
    with open(arguments.output, 'w') as handle:
        json.dump(report, handle, indent=2)
    plot(report, arguments.image_dir)
    for name, result in report['variants'].items():
        print('%-24s MAE@90 %6.2f   MAE %6.2f' % (
            name, result['mae_at_90_availability'], result['pooled']['mae']))
    print('overlap - separate:', report['overlap_minus_separate'])


if __name__ == '__main__':
    main()
