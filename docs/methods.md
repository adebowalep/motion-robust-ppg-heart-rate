# Methods: heart rate estimation

## Physiology

Each heartbeat pushes blood into the wrist. Blood absorbs the sensor's green light, so reflected light falls as capillaries fill and rises as they empty. The repetition rate of that waveform is the pulse rate. Arm movement moves blood and shifts the sensor, adding periodic components that are often much stronger than the pulse. The accelerometer records the movement but not the heartbeat.

## Data

TROIKA / IEEE Signal Processing Cup 2015 training recordings: two wrist PPG channels (515 nm; the second is used), a wrist 3-axis accelerometer and chest ECG, all at 125 Hz. Subjects aged 18-35 ran on a treadmill: 30 s rest, four one-minute stages alternating between a slower and a faster speed (8/15 km/h or 6/12 km/h), 30 s rest. The reference is ECG-derived heart rate for 8 s windows advancing by 2 s.

## Pipeline

| Step | Choice | Reason |
|---|---|---|
| Band-pass | Butterworth order 3, 40-240 BPM, second-order sections, forwards and backwards | Removes drift and high-frequency noise without phase shift |
| Windows | 8 s, 2 s hop | Matches the reference; compared with 6 s and 10 s using window-end alignment |
| Noise cancellation | Per-window ridge regression of PPG on x, y, z shifted by up to 4 samples each way | Models how movement leaks into the optical signal with short delays |
| Spectrum | Hann window, FFT zero-padded to 8,192 points | About 0.9 BPM grid; physical resolution remains about 7.5 BPM |
| Motion aggregation | Sum of per-axis power spectra | A vector magnitude is non-linear and creates sum and difference frequencies |
| Motion suppression | Weak (0.1) down-weighting | Strong suppression also erases a pulse that coincides with cadence |
| Tracking | Forward filter, Gaussian drift of 4 BPM per step, tiny reset probability | The reference changes by 0.85 BPM (median) and 4.8 BPM (99th percentile) per step |
| Estimate | Weighted centre within 4 BPM of the belief maximum | Less quantised than the peak bin |
| Confidence | sqrt(spectral share x belief share) within 6 BPM | High only when the current window and the history agree |

The reference heart rate is used only for scoring, never for estimation.

## Evaluation

Each window is paired by index with its reference. At 90% availability the 10th percentile of confidence is the threshold; estimates at or above it are kept and their absolute errors averaged.

- **Experiments:** one change at a time from the final defaults (`results/experiment_log.csv`). Other window lengths are aligned by window end so that no estimate uses later data than its reference.
- **Parameter robustness:** 486 parameter sets; for each subject, the set was chosen on the other ten and scored on the one held out (`results/cross_validation.json`). The pooled held-out error was 1.63 BPM. The grid and the design were chosen after exploring all recordings.

## Performance by protocol stage

| Stage (nominal schedule) | MAE, all estimates (BPM) |
|---|---|
| Rest at start | 2.60 |
| Slower running | 2.40 |
| Faster running | 1.84 |
| Rest at end | 1.89 |

Errors do not simply grow with speed. The start is hardest: the tracker has no history.

## Failure modes

- Cadence equal to heart rate: cancellation removes the pulse with the motion and the tracker has to coast.
- Abrupt or irregular movement; the largest errors occur in low-confidence windows.
- Weak PPG from poor contact, low perfusion, skin pigmentation or tattoos, or ambient light.
- Confusion with harmonics of the pulse or arm swing.
- Rapid or irregular rhythms, which break the continuity assumption.
- Tissue deformation (grip, wrist flexion) that the accelerometer cannot explain.

## Possible next steps

- Handle cadence-equals-pulse windows explicitly.
- Improve confidence ranking, which is still far from the best possible ordering.
- Reduce lag during heart rate ramps (mean signed error -0.74 BPM).
- Replace zero-phase filtering with a causal design and validate on independent data.
