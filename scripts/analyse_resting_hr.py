"""Resting heart rate by age and sex: results and figures.

Run from the repository root:  python scripts/analyse_resting_hr.py
Writes results/resting_hr.json, results/resting_hr_by_group.csv and
docs/images/resting_hr_*.png.
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ppg_hr import resting  # noqa: E402

DATA_DIR = os.path.join('data', 'crisdb')
IMAGE_DIR = os.path.join('docs', 'images')
COLOURS = {'Female': '#eb6834', 'Male': '#2a78d6'}
MARKERS = {'Female': 's', 'Male': 'o'}
SMALL_GROUP = 20
SEED = 0

plt.rcParams.update({'figure.dpi': 130, 'savefig.bbox': 'tight',
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 11, 'axes.titlelocation': 'left',
                     'legend.frameon': False, 'lines.linewidth': 2})


def group_table(people, rng):
    """Mean resting heart rate and interval for every sex and age group."""
    rows = []
    for (sex, age_group), group in people.groupby(['sex', 'age_group']):
        mean, low, high = resting.bootstrap_mean(group.rhr_clean, rng)
        rows.append({'sex': sex, 'age_group': age_group,
                     'participants': len(group), 'mean_rhr': mean,
                     'ci_low': low, 'ci_high': high,
                     'small_group': len(group) < SMALL_GROUP})
    return pd.DataFrame(rows)


def plot_age_and_sex(table):
    """Resting heart rate against age group, one line per sex."""
    labels = sorted(table.age_group.unique())
    figure, axis = plt.subplots(figsize=(9, 5))
    for sex in ['Female', 'Male']:
        group = table[table.sex == sex]
        x = np.array([labels.index(a) for a in group.age_group])
        axis.errorbar(x, group.mean_rhr,
                      yerr=[group.mean_rhr - group.ci_low,
                            group.ci_high - group.mean_rhr],
                      color=COLOURS[sex], marker=MARKERS[sex], ms=8, capsize=3,
                      label='Women' if sex == 'Female' else 'Men')
    counts = table.set_index(['age_group', 'sex']).participants
    ticks = ['%s\nF %d / M %d' % (a, counts.get((a, 'Female'), 0),
                                  counts.get((a, 'Male'), 0)) for a in labels]
    axis.set_xticks(np.arange(len(labels)))
    axis.set_xticklabels(ticks, fontsize=8)
    axis.set(xlabel='Age group (years), with participants per sex',
             ylabel='Resting heart rate (BPM)',
             title='Post-infarction patients: mean and 95% bootstrap interval')
    axis.legend()
    figure.savefig(os.path.join(IMAGE_DIR, 'resting_hr_by_age_and_sex.png'))
    plt.close(figure)


def plot_distributions(people):
    """Distribution of participant values by sex."""
    figure, axis = plt.subplots(figsize=(9, 3.8))
    bins = np.arange(35, 115, 3)
    for sex in ['Male', 'Female']:
        axis.hist(people[people.sex == sex].rhr_clean, bins=bins, density=True,
                  histtype='step', lw=2, color=COLOURS[sex],
                  label='Women' if sex == 'Female' else 'Men')
    axis.set(xlabel='Resting heart rate (BPM)', ylabel='Density',
             title='The sex difference is small compared with the spread')
    axis.legend()
    figure.savefig(os.path.join(IMAGE_DIR, 'resting_hr_distribution.png'))
    plt.close(figure)


def main():
    """Run the analysis and write all outputs."""
    os.makedirs(IMAGE_DIR, exist_ok=True)
    os.makedirs('results', exist_ok=True)
    rng = np.random.RandomState(SEED)
    full = resting.load_recordings(DATA_DIR)
    usable = full[full.hours >= resting.MIN_HOURS]
    people = resting.per_participant(usable)

    table = group_table(people, rng)
    table.round(3).to_csv(os.path.join('results', 'resting_hr_by_group.csv'),
                          index=False)
    plot_age_and_sex(table)
    plot_distributions(people)

    scenarios = [
        ('all recordings, all samples', full, 'rhr'),
        ('all recordings, implausible samples removed', full, 'rhr_clean'),
        ('cleaned, at least 18 h (primary)', usable, 'rhr_clean'),
        ('primary, baseline only', usable[usable.condition == 'baseline'], 'rhr_clean'),
        ('primary, on medication only',
         usable[usable.condition == 'on therapy'], 'rhr_clean'),
    ]
    sex = {name: resting.sex_difference(frame, rng, column)
           for name, frame, column in scenarios}
    age = {name: {who: resting.age_trend(
        frame if who == 'All' else frame[frame.sex == who], rng, column)
        for who in ['All', 'Female', 'Male']}
        for name, frame, column in scenarios}
    paired = usable.pivot(index='participant', columns='condition',
                          values='rhr_clean').dropna()
    change = paired['on therapy'] - paired['baseline']
    mean, low, high = resting.bootstrap_mean(change.values, rng)
    report = {
        'recordings': len(full),
        'participants': int(full.participant.nunique()),
        'hours': float(full.hours.sum()),
        'short_recordings': int((full.hours < resting.MIN_HOURS).sum()),
        'recordings_over_1pct_implausible': int((full.implausible > 0.01).sum()),
        'sex_difference': sex, 'age_trend': age,
        'medication': {'participants': int(change.size), 'change_bpm': mean,
                       'ci': [low, high]},
    }
    with open(os.path.join('results', 'resting_hr.json'), 'w') as handle:
        json.dump(report, handle, indent=2)
    print(table.round(2).to_string(index=False))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
