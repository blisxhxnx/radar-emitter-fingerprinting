# DFS-Based Radar Emitter Fingerprinting (MATLAB)

Identifies individual radar transmitters by their hardware imperfections ("RF fingerprints"), using **Discrete Fourier Series (DFS)** harmonic features. The DFS is computed manually, so the core runs without any toolboxes.

## Scripts

### `radar_fingerprinting_basic.m`
An introductory version. It simulates two radars (A and B) with mild and strong amplitude-modulation imperfections, adds noise at a fixed SNR (10 dB), and compares them by their first 10 DFS harmonic magnitudes.

### `radar_fingerprinting_advanced.m`
A full simulation study:
- **8 emitters**, each with a randomized hardware model (AM distortion, phase noise, frequency offset, I/Q gain and phase imbalance, power-amplifier nonlinearity and timing jitter)
- **20 DFS harmonics** used as the fingerprint feature vector
- **k-NN (nearest-neighbour) classifier** with a 60/40 train/test split
- **Monte Carlo evaluation:** 50 trials per SNR, with SNR swept over 20, 15, 10, 5 and 0 dB
- **Plots:** accuracy vs SNR, confusion matrix at the best SNR, PCA view of the feature distribution (computed with SVD), fingerprint comparison, accuracy vs number of harmonics, distance analysis and spectrum comparison

## Run
Open either script in MATLAB and run it. No data files are needed because all signals are simulated, and `rng(1)` makes the advanced results reproducible. The signal processing needs no toolboxes; the `gscatter` plot uses the Statistics and Machine Learning Toolbox.
