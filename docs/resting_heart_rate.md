# Resting heart rate by age and sex

## Questions

1. Does resting heart rate rise until middle age and then fall?
2. Is it higher in women than in men?

## Data and method

Day-long heart rate series (1 Hz) derived from ECG recordings of the Cardiac Arrhythmia Suppression Trial (CAST): patients with a myocardial infarction within the previous two years and frequent ventricular premature beats. The series used here were smoothed and resampled by a third party to resemble wearable output.

- 1,537 recordings, 806 participants, about 36,100 hours. Most participants have a baseline and an on-medication recording.
- Six metadata entries have no recording (all men under 35), so ages are 35-79.
- Resting heart rate: 5th percentile of a recording.
- **Primary analysis:** samples outside 30-220 BPM removed, recordings under 18 h excluded, one value per participant (143 women, 660 men). Intervals are percentile bootstraps over participants; their bounds shift by about 0.1 BPM with the random seed or draw order.

## Sex difference (women minus men)

| Analysis | Difference, BPM (95% CI) |
|---|---|
| All recordings, all samples | 2.6 (0.5 to 4.7) |
| Implausible samples removed | 3.2 (1.2 to 5.3) |
| **Primary** | **3.1 (1.0 to 5.2)** |
| Primary, baseline only | 4.0 (1.7 to 6.4) |
| Primary, on medication only | 2.8 (0.6 to 5.0) |

The direction is consistent. The effect is small (Cohen's d 0.26) relative to the spread between people.

![Distribution by sex](images/resting_hr_distribution.png)

## Age

![By age and sex](images/resting_hr_by_age_and_sex.png)

| Group | Linear trend, BPM per decade (95% CI) | Curvature, BPM per decade squared (95% CI) |
|---|---|---|
| All | -1.1 (-2.0 to -0.2) | -0.18 (-0.90 to 0.59) |
| Women | -3.9 (-5.9 to -2.1) | -0.92 (-2.33 to 0.60) |
| Men | -0.7 (-1.7 to 0.3) | 0.07 (-0.68 to 0.87) |

- Women's values are highest in the 40s and fall afterwards. The lower value at 35-39 rests on **two women**, and groups from 40 to 54 hold 4-10 each.
- Men are roughly flat.
- A rise-then-fall shape needs negative curvature; every interval includes zero. **It is not established.**

## Medication

In 719 participants with both recordings, resting heart rate was 1.9 BPM lower on study medication (95% CI 1.2 to 2.5 lower). This is a within-person comparison without a control group.

## Possible explanations (hypotheses)

Smaller average heart size and stroke volume in women; differing disease severity among younger women who have an infarction; survivor effects at older ages; unrecorded medication such as beta-blockers; fitness, smoking and body mass. These data cannot separate them.

## Context

Large consumer-wearable analyses (for example, Fitbit's 2018 report) have described higher resting heart rate in women and a peak in middle age. The present cohort agrees on the direction of the sex difference but does not reproduce a clear middle-age peak. Population, age range, definition, sensor and era all differ.

## Limitations

Observational, historical, mostly male, patients only, ages 35-79; derived and smoothed data; no activity, sleep or medication covariates; two correlated recordings per person in the raw data; several subgroup comparisons without multiplicity correction. The findings do not describe healthy adults and are not diagnostic.

## What would strengthen the conclusions

Medication and clinical covariates in a mixed-effects model; measured rest or sleep from accelerometry; more women and younger adults; a healthy comparison group using the same device; longitudinal follow-up.
