# HIPPO-C

**Modelling, detecting and reading the atmosphere of the young planet HIP 67522 c**

Dhiti Doddamreddy ([@doddamre](https://github.com/doddamre)), Beatriz Moraes Schlittler ([@besch07](https://github.com/besch07)) and Jessica Syafaq Muthmaina ([@yourastrophysicist](https://github.com/yourastrophysicist))

Computational Astrophysics 2026-27, University of Padova

---

**Context.** HIP 67522 c is a transiting planet around a 17 Myr old star. Young planets like it are rare and still contracting, so their transits and atmospheres test how planets form and evolve.

**Aims.** We build the full chain from a transit model to an atmospheric retrieval, in one Python package (`daneel`) and three assignments.

**Methods.** We model the transit of HIP 67522 c with `batman`, detect transits in TESS light curves with a Random Forest and a convolutional neural network (CNN), and compute and retrieve transmission spectra with TauREx 3.

**Results.** On the TESS test set, the Random Forest reaches an area under the ROC curve of 0.89 and the CNN 0.82. A retrieval of a synthetic spectrum of HIP 67522 c recovers all six input parameters within 1σ (Table 4). A retrieval of the JWST spectrum of its sibling HIP 67522 b finds two solutions, one hot and one cool, with abundances about 2 dex below the published values but a similar H<sub>2</sub>O/CO<sub>2</sub> ratio (Table 5).

---

## 1. Repository

| Folder | Content |
|---|---|
| `src/daneel/` | The `daneel` package: input parameters, transit model, Random Forest and CNN detection |
| `assignment1/` | Assignment 1, Git and the shared repository |
| `assignment2/` | Assignment 2, transit modelling and detection |
| `assignment3/` | Assignment 3, atmospheres with TauREx |
| `data/` | TESS light curves (`tess_data.csv`) and the NASA Exoplanet Archive entry for HIP 67522 c |
| `run_daneel/`, `examples/` | Input files for the `daneel` command |
| `rf_results/`, `CNN/` | Output of `daneel -d rf` and `daneel -d cnn` |
| `tests/`, `docs/` | Unit tests and Sphinx documentation |

Every task reports the hash and date of its commit, either in the submission report or in its own text file.

## 2. Installation

Requires Python 3.10 or newer.

```bash
git clone https://github.com/doddamre/HIPPO-C.git
cd HIPPO-C
pip install .                  # or: pip install -e '.[dev,docs]' for tests and docs
```

## 3. Quick start

```bash
daneel -i run_daneel/parameters.yaml --transit --output lightcurve.png   # transit light curve
daneel -i run_daneel/parameters.yaml --detection rf                      # Random Forest detector
daneel -i run_daneel/parameters.yaml --detection cnn                     # CNN detector
```

| Option | Meaning |
|---|---|
| `-i, --input` | YAML input file (required) |
| `-t, --transit` | Compute the transit light curve |
| `-d, --detection` | Run transit detection, `rf` or `cnn` |
| `-a, --atmosphere` | Reserved for the atmosphere challenges |
| `-o, --output` | Output path for the transit plot (default `lc.png`) |

## 4. Parameters

All values below are the ones in the input files of this repository. Each table names the YAML key or file that holds them.

**Table 1.** Transit parameters of HIP 67522 c (`transit` section of `run_daneel/parameters.yaml`).

| Parameter | Symbol | Value | Unit | Key |
|---|---|---|---|---|
| Orbital period | $P$ | $14.334892 \pm 0.000012$ | d | `per` |
| Planet-to-star radius ratio | $R_p/R_\star$ | $0.0528^{+0.0023}_{-0.0024}$ | | `rp` |
| Scaled semi-major axis | $a/R_\star$ | $19.14^{+0.63}_{-0.81}$ | | `a` |
| Inclination | $i$ | $89.20^{+1.75}_{-0.64}$ | deg | `inc` |
| Eccentricity | $e$ | $0.077$ | | `ecc` |
| Argument of periastron | $\omega$ | $186.6$ | deg | `w` |
| Mid-transit time | $t_0$ | $0$ | d | `t0` |
| Quadratic limb darkening | $u_1, u_2$ | $0.322, 0.221$ | | `u` |

Source: Barber et al. (2024), through the NASA Exoplanet Archive (`data/hip67522c_nasa_archive.csv`). The model uses the central values.

**Table 2.** Transit detection settings (`detection` section of `run_daneel/parameters.yaml`).

| Parameter | Value | Key |
|---|---|---|
| *Data* | | |
| Dataset | `data/tess_data.csv` | `data_path` |
| Flux bins per light curve | 1000 | `n_bins` |
| Fraction kept for testing | 0.2 | `test_size` |
| Random seed | 42 | `random_state` |
| Class size after augmentation (training set only) | 350 | `samples_per_class` |
| Standardise features | no | `use_scaler` |
| *Random Forest* | | |
| Number of trees | 500 | `random_forest.n_estimators` |
| Maximum depth | no limit | `random_forest.max_depth` |
| *CNN* | | |
| Convolutional filters | 64, 128, 256 | `cnn.network.conv_filters` |
| Convolutional dropout | 0.3, 0.3, 0.4 | `cnn.network.conv_dropout` |
| Dense units | 512, 256, 128 | `cnn.network.dense_units` |
| Dense dropout | 0.2 | `cnn.network.dense_dropout` |
| Learning rate | 0.0005 | `cnn.network.learning_rate` |
| Focal loss $\gamma$, $\alpha$ | 2.5, 0.75 | `cnn.network.focal_gamma`, `focal_alpha` |
| Epochs, batch size, early-stopping patience | 200, 32, 20 | `cnn.epochs`, `batch_size`, `patience` |

**Table 3.** Forward model of HIP 67522 c, Assignment 3 Task A (`assignment3/HIP67522c_assignment3_taskA.par`).

| Parameter | Symbol | Value | Unit | Note |
|---|---|---|---|---|
| Planet radius | $R_p$ | 0.708 | $R_\mathrm{J}$ | Barber et al. (2024) |
| Planet mass | $M_p$ | 0.063 | $M_\mathrm{J}$ | Assumed (about 20 $M_\oplus$); only $M_p < 22\,M_\oplus$ is known (Chakraborty et al. 2026) |
| Stellar effective temperature | $T_\mathrm{eff}$ | 5675 | K | Blackbody star |
| Stellar radius | $R_\star$ | 1.38 | $R_\odot$ | |
| Atmospheric temperature | $T$ | 917 | K | Isothermal, equal to the equilibrium temperature |
| Pressure grid | | 100 layers, $1$ to $10^{6}$ | Pa | |
| He/H<sub>2</sub> ratio | | 0.25 | | H<sub>2</sub> and He fill the rest |
| H<sub>2</sub>O | $\log X$ | $-2.12$ | | Random, uniform in $\log X \in [-8, -2]$, seed 67522 |
| CH<sub>4</sub> | $\log X$ | $-6.41$ | | |
| CO<sub>2</sub> | $\log X$ | $-6.37$ | | |
| CO | $\log X$ | $-2.71$ | | |

Opacities: ExoMol cross-sections at $R = 15\,000$ (0.3 to 50 µm) and HITRAN collision-induced absorption (H<sub>2</sub>-H<sub>2</sub>, H<sub>2</sub>-He), plus Rayleigh scattering. $X$ is the volume mixing ratio. Uncertainty per point: 10 ppm.

**Table 4.** Retrieval of the Task A spectrum, Assignment 3 Task C (`assignment3/assignment3_taskC.txt`).

| Parameter | Prior | Input | Retrieved | Offset |
|---|---|---|---|---|
| $R_p$ ($R_\mathrm{J}$) | $\mathcal{U}(0.3, 2)$ | 0.708 | $0.70812^{+0.00024}_{-0.00025}$ | $+0.5\sigma$ |
| $T$ (K) | $\mathcal{U}(300, 2000)$ | 917 | $918.1 \pm 1.3$ | $+0.9\sigma$ |
| $\log X_\mathrm{H_2O}$ | $\mathcal{U}(-8, -1)$ | $-2.122$ | $-2.128^{+0.008}_{-0.008}$ | $-0.8\sigma$ |
| $\log X_\mathrm{CH_4}$ | $\mathcal{U}(-8, -1)$ | $-6.412$ | $-6.421^{+0.032}_{-0.035}$ | $-0.3\sigma$ |
| $\log X_\mathrm{CO_2}$ | $\mathcal{U}(-8, -1)$ | $-6.372$ | $-6.377^{+0.027}_{-0.028}$ | $-0.2\sigma$ |
| $\log X_\mathrm{CO}$ | $\mathcal{U}(-8, -1)$ | $-2.707$ | $-2.732^{+0.036}_{-0.033}$ | $-0.7\sigma$ |

Data: the Task A spectrum binned to $R = 100$ over 0.6 to 5.3 µm. Sampler: UltraNest, 50 live points. Retrieved values are medians with 16th and 84th percentiles.

**Table 5.** Retrieval of the JWST spectrum of HIP 67522 b, Assignment 3 Task D (`assignment3/assignment3_taskD.txt`).

| Parameter | Prior | Hot solution (77%) | Cool solution (23%) | Thao et al. (2024) |
|---|---|---|---|---|
| $R_p$ at 10 bar ($R_\mathrm{J}$) | $\mathcal{U}(0.3, 2)$ | $0.682^{+0.005}_{-0.003}$ | $0.716^{+0.009}_{-0.007}$ | ... |
| $T$ (K) | $\mathcal{U}(300, 2000)$ | $1386^{+28}_{-46}$ | $1063^{+66}_{-68}$ | $1176^{+22}_{-17}$ ($T_\mathrm{eq}$) |
| $\log X_\mathrm{H_2O}$ | $\mathcal{U}(-12, -1)$ | $-6.05^{+0.08}_{-0.05}$ | $-5.33^{+0.16}_{-0.22}$ | $-3.56^{+0.81}_{-0.96}$ |
| $\log X_\mathrm{CO_2}$ | $\mathcal{U}(-12, -1)$ | $-7.82^{+0.08}_{-0.05}$ | $-7.14^{+0.18}_{-0.19}$ | $-5.56^{+0.81}_{-0.95}$ |
| $\log X_\mathrm{CO}$ | $\mathcal{U}(-12, -1)$ | $-8.4^{+0.6}_{-0.6}$ | $-6.5^{+0.6}_{-0.7}$ | $-3.91^{+1.01}_{-1.09}$ |
| $\log X_\mathrm{CH_4}$ | $\mathcal{U}(-12, -1)$ | $< -8.8$ (95%, full posterior) | $< -8.8$ (95%, full posterior) | not reported |

Data: JWST NIRSpec/G395H, 141 points from 2.74 to 5.16 µm. Fixed: $M_p = 13.8\,M_\oplus$ (Thao et al. 2024), $T_\mathrm{eff} = 5650$ K, $R_\star = 1.38\,R_\odot$, 100 layers from 1 to $10^{6}$ Pa, He/H<sub>2</sub> = 0.25. Sampler: UltraNest, 100 live points. The temperature posterior has two separate peaks, so we split it at 1200 K and give each solution's share of the posterior. Thao et al. (2024) report no retrieved temperature, so their column gives the equilibrium temperature. Their radius is not comparable, because it comes from the white-light transit depth rather than a 10 bar reference level.

## 5. Assignments

### Assignment 1: Git and the shared repository

| Task | Files in `assignment1/` |
|---|---|
| A to F | `Assignment1_Submission_report.ipynb`, the submission report |
| B | `assignment1_taskB.txt` |
| C | `taskC_<github username>.txt`, one per member |
| E | `assignment1_taskE.txt`, the conda package list |
| F | Transit of HIP 67522 c: `run_daneel/parameters.yaml` and `run_daneel/HIP_67522_c_transit.png` |

### Assignment 2: transit modelling and detection

| Task | Files |
|---|---|
| A to C, transit model | `assignment2/assignment2_taskA.png`, `_taskB.png`, `_taskC.png`; code in `src/daneel/detection/` |
| D, Random Forest | `assignment2/assignment2_taskD_random_forest.ipynb`, `report_random_forest_assignment2_taskD.txt` |
| E, decision tree | `assignment2/report_decision_tree_assignment2_taskE.txt` |
| F, CNN | `assignment2/Assignment2_taskF.ipynb`, `report_cnn_assignment2_taskF.txt`, figures for four network configurations |
| G, `daneel -d rf` | `src/daneel/detection/classifiers.py`, output in `rf_results/` |
| H, `daneel -d cnn` | `src/daneel/detection/classifiers.py`, output in `CNN/` |

### Assignment 3: atmospheres with TauREx

Tasks A and C use HIP 67522 c. Tasks B and D use HIP 67522 b, because HIP 67522 c has no published JWST transmission spectrum. All files are in `assignment3/`.

| Task | Files |
|---|---|
| A, forward model | `HIP67522c_assignment3_taskA.ipynb`, `.par`, `_spectrum.dat`, `_spectrum.png`, `_parameters.txt` |
| B, JWST spectrum (Thao et al. 2024) | `HIP67522b_spectrum_assignment3_taskB.dat`, `HIP67522b_spectrum_assignment3.png`, `HIP67522b_Thao2024_report_assignment3_TaskB.txt` |
| C, retrieval of the Task A spectrum | `HIP67522c_assignment3_taskC.ipynb`, `assignment3_taskC.txt`, `assignment3_taskC.png`, `assignment3_taskC_spectrum.png` |
| D, retrieval of the JWST spectrum | `HIP67522b_assignment3_taskD.ipynb`, `assignment3_taskD.txt`, `assignment3_taskD_spectrum.png`, `assignment3_taskD_posteriors.png` |

Open the notebooks from `assignment3/`, because they read their input files from their own folder. Before running a `.par` file on another machine, change `xsec_path` and `cia_path` to your opacity tables. The retrieval `.h5` files are too large for the repository and are not included.

## 6. Transit detection in detail

Both detectors classify the TESS light curves in `data/tess_data.csv` as planet or non-planet, with the settings of Table 2:

1. Read the flux columns (`flux_0000` to `flux_0999`) and the `label` column (0 = non-planet, 1 = planet).
2. Split the data into training and test sets, keeping the class balance in both.
3. Balance the training set only, with light augmentation (noise, scaling and shifts).
4. Train the Random Forest or the 1D CNN.
5. Choose a decision threshold from the ROC curve (Youden's J statistic), besides the default of 0.5.
6. Print the statistics and save the results.

| Output | Random Forest (`rf_results/`) | CNN (`CNN/`) |
|---|---|---|
| Report | `report_random_forest.txt` | `report_CNN.txt` |
| Confusion matrix | `confusion_matrix_rf.png` | `confusion_matrix_final.png` |
| Diagnostics | `roc_curve_rf.png`, `pr_curve_rf.png`, `probability_hist_rf.png` | `training_history_final.png`, `sample_lightcurves_predictions.png` |
| Trained model | `tess_rf_model.joblib` | `tess_model_final.keras`, `best_model_final.keras` |
| Optimal threshold | `rf_optimal_threshold.npy` | `optimal_threshold.npy` |

## 7. Development

```bash
pytest              # unit tests
ruff check .        # style
make -C docs html   # documentation
```

## Acknowledgements

The `daneel` package and the course material are by Tiziano Zingales (tiziano.zingales@unipd.it); course documentation at <https://tiziano1590.github.io/comp_astro_26/>. The JWST spectrum of HIP 67522 b is from Thao et al. (2024), AJ, 168, 297, through the NASA Exoplanet Archive. Licensed under the GNU General Public License v3.0.
