# Protocol: independent evaluation on PPG-DaLiA

Written before any PPG-DaLiA result was computed. Changes made after seeing results must be listed under *Deviations*.

## Question

How accurate is the estimator, unchanged, on everyday activities with a different wrist device, and how much worse is it when arm movement and heart rate share a frequency?

## Frozen method

- Code: commit `4da0b46` (method files `src/ppg_hr/{preprocessing,motion,tracking,pipeline,config}.py`).
- Parameters: the defaults in `config.py`, adapted to the sampling rate by the two rules below and nothing else.

| Adaptation | Rule | Value at 64 Hz |
|---|---|---|
| Accelerometer sampling | Polyphase resampling from 32 Hz to the PPG rate | 64 Hz |
| Noise cancellation delay | Keep the delay in seconds (4 samples at 125 Hz = 32 ms) | 2 samples |
| FFT length | Keep the frequency grid near 0.92 BPM | 4,096 |

Each subject's recording is processed as one continuous series. The tracker is not reset between activities.

## Data

PPG-DaLiA (Reiss, Indlekofer, Schmidt; doi:10.24432/C53890): 15 subjects, wrist PPG at 64 Hz and accelerometer at 32 Hz, chest-ECG reference for 8 s windows every 2 s. All subjects and all windows, including transitions, are scored. Nothing is excluded for signal quality.

Before the first run, confirm file structure and activity codes against the dataset's own readme.

## Outcomes

**Primary:** mean absolute error (MAE) at 90% availability, pooled over all windows.

**Secondary**

- Pooled MAE over all windows; mean and standard deviation of per-subject MAE; 95% bootstrap interval over subjects.
- MAE per subject and per activity.
- Error against availability.
- Two fixed ablations: without noise cancellation (`anc_lags=None`, `motion_suppression=0.9`) and without tracking (`transition_std_bpm=1e4`, `reset_prob=1`).

## Cadence overlap analysis

For each 8 s window:

- **Motion intensity:** root of the summed variance of the three band-passed (40-240 BPM) accelerometer axes, in g.
- **Motion frequency:** the largest peak of the summed accelerometer power spectrum.
- **Still:** intensity at or below 0.1 g.
- **Moving, overlap:** intensity above 0.1 g and the ECG heart rate within 6 BPM of 0.5, 1 or 2 times the motion frequency.
- **Moving, separate:** all other moving windows.

The reference is used to define these groups only after estimation.

**Hypothesis:** MAE is higher for *moving, overlap* than for *moving, separate*. Reported as the per-subject paired difference with a bootstrap interval, using subjects that have both kinds of window.

## Improvement phase (after the frozen test)

- Development subjects: S1, S3, S5, S7, S9, S11, S13, S15. Held out: S2, S4, S6, S8, S10, S12, S14.
- Error analysis and tuning use development subjects only. A changed method is scored once on the held-out subjects and compared with the frozen method on the same subjects.
- The held-out subjects will already have been seen in aggregate during the frozen test; report this.

## Interpretation limits

One additional device and 15 mostly young, healthy adults. The result does not establish performance in patients, during sleep or over multiple days.

## Deviations

None so far.
