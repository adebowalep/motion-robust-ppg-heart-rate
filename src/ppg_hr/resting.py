"""Resting heart rate from day-long recordings, by age and sex.

Input: one ``<subject>.npz`` file per recording holding an ``hr`` array (BPM,
1 Hz) and a ``metadata.csv`` with columns subject, age (five-year group), sex.
Subject IDs end in ``a`` (baseline) or ``b`` (on study medication); the rest of
the ID identifies the participant.

Resting heart rate is the 5th percentile of the day-long series.
"""
import csv
import glob
import os

import numpy as np
import pandas as pd

RHR_PERCENTILE = 5
PLAUSIBLE_BPM = (30, 220)
MIN_HOURS = 18
SECONDS_PER_HOUR = 3600
N_BOOTSTRAP = 10000
N_TREND_BOOTSTRAP = 2000


def load_metadata(path):
    """
    Read demographics.

    Args:
        path: metadata CSV file.

    Returns:
        dict subject -> {'age': age group, 'sex': sex}.
    """
    with open(path) as handle:
        return {row['subject']: {'age': row['age'], 'sex': row['sex']}
                for row in csv.DictReader(handle)}


def summarise_recording(hr, percentile=RHR_PERCENTILE,
                        plausible=PLAUSIBLE_BPM):
    """
    Resting heart rate and quality measures of one recording.

    Args:
        hr: 1-D heart rate series in BPM sampled at 1 Hz.
        percentile: percentile used as resting heart rate.
        plausible: (low, high) limits of physiologically plausible samples.

    Returns:
        dict with hours, rhr (all samples), rhr_clean (plausible samples only)
        and the share of implausible samples.
    """
    hr = np.asarray(hr, dtype=float)
    keep = np.isfinite(hr) & (hr >= plausible[0]) & (hr <= plausible[1])
    return {'hours': hr.size / SECONDS_PER_HOUR,
            'rhr': np.percentile(hr, percentile),
            'rhr_clean': np.percentile(hr[keep], percentile),
            'implausible': 1 - keep.mean()}


def load_recordings(data_dir):
    """
    Summarise every recording in a folder.

    Args:
        data_dir: folder with .npz files and metadata.csv.

    Returns:
        DataFrame with one row per recording.

    Raises:
        FileNotFoundError: if the folder holds no recordings.
    """
    paths = sorted(glob.glob(os.path.join(data_dir, '*.npz')))
    if not paths:
        raise FileNotFoundError('No .npz recordings found in ' + data_dir)
    metadata = load_metadata(os.path.join(data_dir, 'metadata.csv'))
    rows = []
    for path in paths:
        subject = os.path.splitext(os.path.basename(path))[0]
        with np.load(path) as archive:
            summary = summarise_recording(archive['hr'])
        rows.append(dict(
            summary, subject=subject, participant=subject[:-1],
            condition='baseline' if subject.endswith('a') else 'on therapy',
            age_group=metadata[subject]['age'], sex=metadata[subject]['sex']))
    return pd.DataFrame(rows)


def per_participant(frame, column='rhr_clean'):
    """
    Average each participant's recordings.

    Args:
        frame: DataFrame from load_recordings.
        column: value column.

    Returns:
        DataFrame with one row per participant.
    """
    keys = ['participant', 'sex', 'age_group']
    return frame.groupby(keys)[column].mean().reset_index()


def bootstrap_mean(values, rng, n_bootstrap=N_BOOTSTRAP):
    """
    Mean with a percentile-bootstrap 95% confidence interval.

    Args:
        values: 1-D array.
        rng: numpy RandomState.
        n_bootstrap: number of resamples.

    Returns:
        (mean, low, high).
    """
    values = np.asarray(values)
    draws = rng.randint(values.size, size=(n_bootstrap, values.size))
    low, high = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def sex_difference(frame, rng, column='rhr_clean', n_bootstrap=N_BOOTSTRAP):
    """
    Female minus male mean resting heart rate, resampling participants.

    Args:
        frame: DataFrame from load_recordings.
        rng: numpy RandomState.
        column: value column.
        n_bootstrap: number of resamples.

    Returns:
        dict with counts, means, difference, 95% interval and Cohen's d.
    """
    people = per_participant(frame, column)
    female = people[people.sex == 'Female'][column].values
    male = people[people.sex == 'Male'][column].values
    resampled = [
        v[rng.randint(v.size, size=(n_bootstrap, v.size))].mean(axis=1)
        for v in (female, male)]
    low, high = np.percentile(resampled[0] - resampled[1], [2.5, 97.5])
    pooled_sd = np.sqrt(
        ((female.size - 1) * female.var(ddof=1)
         + (male.size - 1) * male.var(ddof=1))
        / (female.size + male.size - 2))
    difference = female.mean() - male.mean()
    return {'n_female': int(female.size), 'n_male': int(male.size),
            'female_mean': float(female.mean()),
            'male_mean': float(male.mean()),
            'difference': float(difference), 'ci_low': float(low),
            'ci_high': float(high),
            'cohens_d': float(difference / pooled_sd)}


def age_trend(frame, rng, column='rhr_clean', n_bootstrap=N_TREND_BOOTSTRAP):
    """
    Linear slope and quadratic curvature of resting heart rate against age.

    A rise followed by a fall requires negative curvature.

    Args:
        frame: DataFrame from load_recordings.
        rng: numpy RandomState.
        column: value column.
        n_bootstrap: number of participant resamples.

    Returns:
        dict with slope (BPM per decade), curvature (BPM per decade squared)
        and their 95% intervals.
    """
    people = per_participant(frame, column)
    # '45-49' -> 47.5 years, expressed in decades relative to age 60.
    age = (people.age_group.str[:2].astype(float) + 2.5 - 60).values / 10
    values = people[column].values

    def fit(index):
        return (np.polyfit(age[index], values[index], 1)[0],
                np.polyfit(age[index], values[index], 2)[0])

    slope, curvature = fit(np.arange(age.size))
    resampled = np.array([fit(rng.randint(age.size, size=age.size))
                          for _ in range(n_bootstrap)])
    low, high = np.percentile(resampled, [2.5, 97.5], axis=0)
    return {'slope': float(slope), 'slope_ci': [float(low[0]), float(high[0])],
            'curvature': float(curvature),
            'curvature_ci': [float(low[1]), float(high[1])]}
