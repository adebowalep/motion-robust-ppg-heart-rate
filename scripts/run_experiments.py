"""Controlled parameter comparisons and leave-one-subject-out validation.

Run from the repository root:  python scripts/run_experiments.py
Writes results/experiment_log.csv and results/cross_validation.json.
Takes about 20 minutes.
"""
import csv
import itertools
import json
import os

import numpy as np

from ppg_hr.config import HOP_SECONDS, WINDOW_SECONDS
from ppg_hr.evaluation import mae_at_availability
from ppg_hr.io import list_recordings, load_reference, load_signals
from ppg_hr.pipeline import estimate_pulse_rate

DATA_DIR = os.path.join('data', 'troika')
RESULTS_DIR = 'results'

# First prototype: spectral suppression and tracking, no noise cancellation.
BASELINE = dict(anc_lags=None, motion_suppression=0.9, evidence_exponent=1.5,
                evidence_floor=1e-3, transition_std_bpm=5.0, reset_prob=1e-4)

# One-factor-at-a-time changes around the final defaults.
ABLATIONS = [
    ('no accelerometer at all', dict(anc_lags=None, motion_suppression=0.0)),
    ('no noise cancellation, suppression 0.9',
     dict(anc_lags=None, motion_suppression=0.9)),
    ('noise cancellation lag 0 (instantaneous only)', dict(anc_lags=0)),
    ('noise cancellation lags 1', dict(anc_lags=1)),
    ('noise cancellation lags 10', dict(anc_lags=10)),
    ('ridge 1e-1', dict(anc_ridge=1e-1)),
    ('spectral suppression 0', dict(motion_suppression=0.0)),
    ('spectral suppression 0.9', dict(motion_suppression=0.9)),
    ('window 6 s', dict(window_seconds=6.0)),
    ('window 10 s', dict(window_seconds=10.0)),
    ('filter order 2', dict(filter_order=2)),
    ('filter order 4', dict(filter_order=4)),
    ('FFT length 2048', dict(fft_length=2048)),
    ('FFT length 16384', dict(fft_length=16384)),
    ('transition std 2 BPM', dict(transition_std_bpm=2.0)),
    ('transition std 8 BPM', dict(transition_std_bpm=8.0)),
    ('no temporal tracking', dict(transition_std_bpm=1e4, reset_prob=1.0)),
    ('evidence floor 1e-3', dict(evidence_floor=1e-3)),
    ('evidence exponent 2', dict(evidence_exponent=2.0)),
    ('confidence half width 3 BPM', dict(confidence_half_width=3.0)),
    ('confidence half width 15 BPM', dict(confidence_half_width=15.0)),
]

# Grid searched inside each cross-validation fold.
GRID = dict(anc_lags=[2, 4, 6], motion_suppression=[0.0, 0.1, 0.3],
            evidence_exponent=[0.5, 1.0, 1.5],
            evidence_floor=[0.05, 0.1, 0.2],
            transition_std_bpm=[3.0, 4.0, 5.0], reset_prob=[1e-6, 1e-4])


def load_recordings(data_dir=DATA_DIR):
    """Load every recording as (name, subject, signals, reference)."""
    return [(name, name.split('_')[0], load_signals(data_path),
             load_reference(reference_path))
            for name, data_path, reference_path in list_recordings(data_dir)]


def run_configuration(recordings, params):
    """Return per-recording (errors, confidence) for one parameter set."""
    results = []
    for _, _, signals, reference in recordings:
        window = params.get('window_seconds', WINDOW_SECONDS)
        estimates, confidence = estimate_pulse_rate(*signals, **params)
        # Align other window lengths by window end, so no estimate sees data
        # later than the reference window it is compared with.
        shift = int(round((window - WINDOW_SECONDS) / HOP_SECONDS))
        if shift > 0:  # longer window: nothing is available for the first ones
            estimates = np.r_[[estimates[0]] * shift, estimates]
            confidence = np.r_[[0.0] * shift, confidence]
        elif shift < 0:
            estimates, confidence = estimates[-shift:], confidence[-shift:]
        n_paired = min(len(estimates), len(reference))
        results.append((estimates[:n_paired] - reference[:n_paired],
                        confidence[:n_paired]))
    return results


def pooled_metrics(results):
    """MAE at 90% availability and overall MAE across recordings."""
    errors = np.hstack([r[0] for r in results])
    confidence = np.hstack([r[1] for r in results])
    return (mae_at_availability(errors, confidence),
            float(np.mean(np.abs(errors))))


def ablation_log(recordings):
    """Compare the baseline, the final defaults and single-factor changes."""
    experiments = ([('baseline (spectral suppression only)', BASELINE),
                    ('final defaults', {})] + ABLATIONS)
    reference = None
    rows = []
    for label, params in experiments:
        mae90, mae = pooled_metrics(run_configuration(recordings, params))
        if label == 'final defaults':
            reference = mae90
        rows.append([label, json.dumps(params),
                    round(mae90, 3), round(mae, 3)])
    for row in rows:
        row.append(round(row[2] - reference, 3))
    with open(os.path.join(RESULTS_DIR, 'experiment_log.csv'), 'w',
              newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['experiment', 'parameters_changed',
                         'mae_at_90_availability', 'overall_mae',
                         'delta_vs_final'])
        writer.writerows(rows)
    for row in rows:
        print('%-46s MAE90 %6.2f  MAE %6.2f' % (row[0], row[2], row[3]))


def leave_one_subject_out(recordings):
    """Select grid parameters on all other subjects, score the held-out one."""
    names = list(GRID)
    configurations = [dict(zip(names, values))
                      for values in itertools.product(*GRID.values())]
    all_results = [run_configuration(recordings, c) for c in configurations]
    subjects = sorted({r[1] for r in recordings})
    held_out_results, folds = [], []
    for subject in subjects:
        train = [i for i, r in enumerate(recordings) if r[1] != subject]
        test = [i for i, r in enumerate(recordings) if r[1] == subject]
        scores = [pooled_metrics([res[i] for i in train])[0]
                  for res in all_results]
        best = int(np.argmin(scores))
        held_out = [all_results[best][i] for i in test]
        held_out_results.extend(held_out)
        folds.append({'held_out_subject': subject,
                      'selected': configurations[best],
                      'train_mae90': scores[best],
                      'held_out_mae90': pooled_metrics(held_out)[0]})
        print('subject %s: train %.2f held-out %.2f' % (
            subject, scores[best], folds[-1]['held_out_mae90']))
    mae90, mae = pooled_metrics(held_out_results)
    in_sample = [pooled_metrics(res)[0] for res in all_results]
    summary = {'n_configurations': len(configurations),
               'held_out_pooled_mae90': mae90,
               'held_out_pooled_mae': mae,
               'in_sample_best_mae90': float(min(in_sample)),
               'in_sample_best': configurations[int(np.argmin(in_sample))],
               'grid_mae90_median': float(np.median(in_sample)),
               'grid_mae90_worst': float(max(in_sample)),
               'folds': folds}
    with open(os.path.join(RESULTS_DIR, 'cross_validation.json'), 'w') as handle:
        json.dump(summary, handle, indent=2)
    print({k: v for k, v in summary.items() if k != 'folds'})


if __name__ == '__main__':
    os.makedirs(RESULTS_DIR, exist_ok=True)
    data = load_recordings()
    ablation_log(data)
    leave_one_subject_out(data)
