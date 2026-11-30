# Data

No data is stored in this repository. Place files here as follows.

## `data/troika/` (pulse rate estimation)

The training recordings of the TROIKA / IEEE Signal Processing Cup 2015 dataset:
`DATA_<name>.mat` (6-row `sig` matrix: ECG, PPG1, PPG2, accelerometer x, y, z,
sampled at 125 Hz) and `REF_<name>.mat` (`BPM0`, ECG-derived heart rate per 8 s
window, 2 s step). Results here use 12 recordings: 01-08 and 10-12
(`TYPE01`/`TYPE02`, subject 04 twice).

The dataset authors allow free use for academic research with citation:

> Z. Zhang, Z. Pi, B. Liu, "TROIKA: A general framework for heart rate
> monitoring using wrist-type photoplethysmographic signals during intensive
> physical exercise," IEEE Trans. Biomed. Eng., 62(2):522-531, 2015.
> doi:10.1109/TBME.2014.2359372

## `data/ppg_dalia/` (independent evaluation)

PPG-DaLiA, downloaded from <https://archive.ics.uci.edu/dataset/495/ppg+dalia>,
laid out as `data/ppg_dalia/S1/S1.pkl` ... `S15/S15.pkl`. The files are Python
pickles, which can run code when loaded: use only the official download.

The UCI page lists CC BY 4.0, while the authors' page
(<https://ubi29.informatik.uni-siegen.de/usi/data_ppgdalia.html>) allows
scientific, non-commercial use. This project follows the stricter terms.

> A. Reiss, I. Indlekofer, P. Schmidt, K. Van Laerhoven, "Deep PPG: Large-Scale
> Heart Rate Estimation with Convolutional Neural Networks," Sensors,
> 19(14):3079, 2019. Dataset: doi:10.24432/C53890

## `data/crisdb/` (resting heart rate)

One `<subject>.npz` file per recording with an `hr` array (BPM at 1 Hz), plus
`metadata.csv` with columns `subject,age,sex`.

The analysis used a third-party derivative of the PhysioNet CAST RR Interval
Sub-Study Database in which the ECG-derived heart rate was smoothed and
resampled to 1 Hz (1,537 recordings). That derivative is not redistributed here,
so reproducing the numbers exactly requires the same export; converting the
original database yourself may give different values. The source database is
available under the Open Data Commons Attribution License v1.0:
<https://physionet.org/content/crisdb/1.0.0/>

> Stein PK, Domitrovich PP, Kleiger RE, Schechtman KB, Rottman JN. Clinical and
> demographic determinants of heart rate variability in patients post
> myocardial infarction. Clin Cardiol. 2000;23(3):187-194.
>
> Goldberger AL et al. PhysioBank, PhysioToolkit, and PhysioNet.
> Circulation. 2000;101(23):e215-e220.
