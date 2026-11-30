# Motion-robust heart rate from wrist PPG

[![tests](https://github.com/adebowalep/motion-robust-ppg-heart-rate/actions/workflows/tests.yml/badge.svg)](https://github.com/adebowalep/motion-robust-ppg-heart-rate/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

Estimates heart rate from a wrist optical (PPG) sensor during running, using a 3-axis accelerometer to remove movement artefacts, and reports how much each estimate can be trusted. A companion analysis studies resting heart rate by age and sex in day-long recordings from post-heart-attack patients.

![Noise cancellation exposes the pulse](docs/images/noise_cancellation.png)

## Results

Evaluated on 12 treadmill recordings from the TROIKA dataset (11 subjects, 59 minutes, 1,726 windows) against ECG-derived heart rate.

| Metric | Value (BPM) |
|---|---|
| **Mean absolute error, most confident 90% of estimates** | **1.65** |
| Same, parameters selected leave-one-subject-out | 1.63 |
| Mean absolute error, all estimates | 2.15 |
| Median absolute error | 1.07 |
| Root mean squared error | 4.00 |
| Estimates within 5 BPM | 89.9% |

> **Read these as development results.** The method was designed while looking at all 12 recordings. Leave-one-subject-out selection shows the parameter values are not fragile, but it does not remove optimism from the design choices. No independent dataset has been evaluated.

## How it works

```mermaid
flowchart LR
    A[PPG + accelerometer<br>125 Hz] --> B[Band-pass<br>40-240 BPM]
    B --> C[8 s windows<br>every 2 s]
    C --> D[Noise cancellation<br>ridge regression on<br>lagged acceleration]
    D --> E[Power spectrum +<br>mild motion suppression]
    E --> F[Probabilistic<br>tracking]
    F --> G[Heart rate +<br>confidence]
```

1. **Noise cancellation.** In each window, whatever the accelerometer can linearly predict is subtracted from the PPG.
2. **Tracking.** A forward (hidden Markov) filter keeps a probability for every heart rate, so a brief motion peak does not take over.
3. **Confidence.** The geometric mean of how concentrated the current spectrum and the tracker belief are around the estimate. It is a ranking score, not a probability.

Details: [docs/methods.md](docs/methods.md).

### What mattered

Change in error (most confident 90%) when one component is altered:

| Variant | MAE (BPM) |
|---|---|
| **Final** | **1.65** |
| Instantaneous noise cancellation only (no time lags) | 8.87 |
| No noise cancellation (spectral suppression instead) | 15.69 |
| No temporal tracking | 3.56 |
| No accelerometer at all | 18.48 |

All 23 configurations: [results/experiment_log.csv](results/experiment_log.csv).

### Tracking and confidence

![Estimates against ECG reference: best-case and hardest recordings](docs/images/tracking.png)

![Error by confidence group](docs/images/confidence_groups.png)

![Error against share of estimates kept](docs/images/error_vs_availability.png)

## Resting heart rate by age and sex

1,537 day-long recordings from 806 patients after a myocardial infarction (CAST trial data). Resting heart rate is the 5th percentile of each series.

![Resting heart rate by age and sex](docs/images/resting_hr_by_age_and_sex.png)

- Women's resting heart rate was **3.1 BPM higher** (95% CI 1.0 to 5.2; small effect, d = 0.26).
- It **declined with age in women** (-3.9 BPM per decade, CI -5.9 to -2.1) and showed no clear trend in men.
- A rise to middle age followed by a fall was **not statistically supported**.

These are associations in a historical patient cohort, not causal or diagnostic findings. Details: [docs/resting_heart_rate.md](docs/resting_heart_rate.md).

## Interactive demo

```bash
pip install -e ".[app]"
streamlit run app/streamlit_app.py
```

Simulate a recording (heart rate, arm swing, motion and noise) or upload a CSV with columns `ppg, acc_x, acc_y, acc_z`, then inspect spectra, estimates and confidence. Try the *arm swing equals heart rate* scenario to see the method fail: the estimate can settle on a wrong frequency while confidence stays moderately high. The simulator is a simplified model and is not evidence of accuracy.

## Quick start

```bash
git clone https://github.com/adebowalep/motion-robust-ppg-heart-rate.git
cd motion-robust-ppg-heart-rate
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,notebooks]"
pytest
```

Tests on synthetic signals run without any data. Add the datasets as described in [data/README.md](data/README.md), then:

```bash
ppg-hr evaluate --data-dir data/troika
python scripts/make_pulse_report.py
python scripts/analyse_resting_hr.py
python scripts/run_experiments.py   # about 20 minutes
```

### Python API

```python
from ppg_hr import estimate_pulse_rate

bpm, confidence = estimate_pulse_rate(ppg, acc_x, acc_y, acc_z, fs=125.0)
```

Inputs are equal-length 1-D arrays covering at least one 8 s window. The first estimate describes seconds 0-8, then one follows every 2 s.

## Repository layout

```
src/ppg_hr/        package: preprocessing, motion, tracking, pipeline, evaluation, resting, demo, cli
app/               Streamlit demo
scripts/           regenerate every result and figure
tests/             synthetic-signal and data tests
notebooks/         guided walkthroughs with outputs
results/           metrics produced by the scripts
docs/              methods, clinical analysis, figures
data/              instructions only; no data is committed
```

## Limitations

- Young adults on a treadmill with a single wrist device; expect worse performance in daily life, sleep, older people, other skin tones or arrhythmia.
- Offline processing: the zero-phase filter needs the whole recording. A device would need causal filtering and re-validation.
- Weakest when arm-swing cadence equals heart rate, during irregular movement and in the first seconds. In simulation, confidence can stay moderately high on a wrong estimate in the first case.
- An estimate is produced even without a usable pulse signal; there is no wear detection.
- Not a medical device. Not for diagnosis or treatment.

## Data and citations

Datasets are not redistributed. Sources, licences and citations: [data/README.md](data/README.md).

## Licence

Code is released under the [MIT licence](LICENSE). The datasets keep their own terms.
