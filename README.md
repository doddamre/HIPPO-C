# HIPPO-C: Computational Astrophysics 2026-27

Group repository for the Computational Astrophysics course (Physics of Data, University of Padova).
Our target is the young planet HIP 67522 c. The repository holds two things:

- `daneel`, the course Python package, which we extend with a transit model and two transit detectors;
- the code, figures and reports we submit for each assignment.

Team: Dhiti Doddamreddy ([@doddamre](https://github.com/doddamre)), Beatriz Moraes Schlittler ([@besch07](https://github.com/besch07)), Jessica Syafaq Muthmaina ([@yourastrophysicist](https://github.com/yourastrophysicist)).

## Repository layout

| Path | Content |
|---|---|
| `src/daneel/` | The `daneel` package: parameters, transit model, Random Forest and CNN detection |
| `tests/` | Unit tests (`pytest`) |
| `docs/` | Sphinx documentation |
| `examples/`, `run_daneel/` | Example input files for the `daneel` command |
| `data/` | TESS light curves (`tess_data.csv`) and the NASA Exoplanet Archive table for HIP 67522 c |
| `rf_results/`, `CNN/` | Output of `daneel -d rf` and `daneel -d cnn` |
| `assignment1/` | Assignment 1: Git and the shared repository |
| `assignment2/` | Assignment 2: transit modelling and detection |
| `assignment3/` | Assignment 3: atmospheres with TauREx |

## Assignments

Each task names its commit hash and date in the submission report, or in its own text file.

### Assignment 1

| Task | Files |
|---|---|
| A to F | `assignment1/Assignment1_Submission_report.ipynb` (submission report) |
| B | `assignment1/assignment1_taskB.txt` |
| C | `assignment1/taskC_<github username>.txt`, one per member |
| E | `assignment1/assignment1_taskE.txt` (conda package list) |
| F | `run_daneel/parameters.yaml`, `run_daneel/HIP_67522_c_transit.png` |

### Assignment 2

| Task | Files |
|---|---|
| A to C | `assignment2/assignment2_taskA.png`, `_taskB.png`, `_taskC.png`; code in `src/daneel/detection/` |
| D, Random Forest | `assignment2/assignment2_taskD_random_forest.ipynb`, `assignment2/report_random_forest_assignment2_taskD.txt` |
| E, decision tree | `assignment2/report_decision_tree_assignment2_taskE.txt` |
| F, CNN | `assignment2/Assignment2_taskF.ipynb`, `assignment2/report_cnn_assignment2_taskF.txt`, figures for four network configurations |
| G, `daneel -d rf` | `src/daneel/detection/classifiers.py`, output in `rf_results/` |
| H, `daneel -d cnn` | `src/daneel/detection/classifiers.py`, output in `CNN/` |

### Assignment 3

All files are in `assignment3/`. Tasks A and C use HIP 67522 c. Tasks B and D use its sibling HIP 67522 b, because HIP 67522 c has no published JWST transmission spectrum.

| Task | Files |
|---|---|
| A, forward model | `HIP67522c_assignment3_taskA.ipynb`, `_taskA.par`, `_taskA_spectrum.dat`, `_taskA_spectrum.png`, `_taskA_parameters.txt` |
| B, observed spectrum | `HIP67522b_spectrum_assignment3_taskB.dat`, `HIP67522b_spectrum_assignment3.png`, `HIP67522b_Thao2024_report_assignment3_TaskB.txt` |
| C, retrieval of the Task A spectrum | `HIP67522c_assignment3_taskC.ipynb`, `assignment3_taskC.txt`, `assignment3_taskC.png`, `assignment3_taskC_spectrum.png` |
| D, retrieval of the JWST spectrum | `HIP67522b_assignment3_taskD.ipynb`, `assignment3_taskD.txt`, `assignment3_taskD_spectrum.png`, `assignment3_taskD_posteriors.png` |

The Assignment 3 notebooks run with TauREx 3 and read their input files from their own folder, so open them from `assignment3/`.
The `.par` files contain local paths to the opacity tables: change `xsec_path` and `cia_path` before running them on another machine.
The retrieval `.h5` files are too large for the repository and are not included.

## Installation

Requires Python 3.10 or newer.

```bash
git clone https://github.com/doddamre/HIPPO-C.git
cd HIPPO-C
pip install .
```

For development, with tests and documentation:

```bash
pip install -e '.[dev,docs]'
```

## Usage

```bash
daneel -i <input_file> --transit [--output lightcurve.png]
daneel -i <input_file> --detection rf
daneel -i <input_file> --detection cnn
```

### Command-line options

- `-i, --input`: input parameter file (required)
- `-t, --transit`: generate a transit light curve from the YAML input
- `-d, --detection`: run transit detection with the chosen method, `rf` (Random Forest) or `cnn` (convolutional neural network)
- `-a, --atmosphere`: reserved for the course atmosphere exercise
- `-o, --output`: output path for the transit plot (default: `lc.png`)

### Examples

```bash
# Transit light curve of HIP 67522 c
daneel -i run_daneel/parameters.yaml --transit --output lightcurve.png

# Train and evaluate the Random Forest detector
daneel -i run_daneel/parameters.yaml --detection rf

# Train and evaluate the CNN detector
daneel -i run_daneel/parameters.yaml --detection cnn
```

## Transit detection (`-d rf`, `-d cnn`)

Both methods classify the TESS light curves in `data/tess_data.csv` as planet or non-planet and evaluate the result on a held-out test set.

### What it does

1. Loads the flux columns (`flux_0000` to `flux_0999`) and the `label` column (0 = non-planet, 1 = planet) from the CSV file.
2. Splits the data into training and test sets, stratified so both keep the same class balance.
3. Balances the training set only, with light augmentation (noise, scaling and shifts), so the test set stays untouched.
4. Trains the Random Forest (`rf`) or the 1D convolutional neural network (`cnn`).
5. Chooses a decision threshold from the ROC curve (Youden's J statistic), in addition to the default threshold of 0.5.
6. Prints the statistics and saves the results (see below).

### Parameters

Both methods read the `detection` section of the YAML file. The dataset settings are shared, and each method has its own subsection:

```yaml
detection:
  data_path: data/tess_data.csv   # path to the dataset
  n_bins: 1000                    # number of flux bins per light curve
  test_size: 0.2                  # fraction of data used for testing
  random_state: 42                # seed for reproducibility
  samples_per_class: 350          # size of each class after augmentation (training set)
  use_scaler: false               # standardize features (optional for forests)
  output_dir: rf_results          # folder for the Random Forest results
  random_forest:                  # passed to the Random Forest
    n_estimators: 500
    max_depth: null               # null = no limit
  cnn:                            # settings for -d cnn
    output_dir: CNN
    epochs: 200
    batch_size: 32
    patience: 20                  # early-stopping patience
    network:
      conv_filters: [64, 128, 256]
      conv_dropout: [0.3, 0.3, 0.4]
      dense_units: [512, 256, 128]
      dense_dropout: 0.2
      learning_rate: 0.0005
      focal_gamma: 2.5
      focal_alpha: 0.75
```

The Random Forest also needs `scikit-learn`, `pandas`, `matplotlib`, `joblib` and `pyyaml`.

### Output

The statistics are printed to the terminal, and the files below are saved in the output folder of each method.

**Random Forest** (`rf_results/`):

| File | Content |
|---|---|
| `report_random_forest.txt` | Hyperparameters, area under the ROC curve, out-of-bag score, and for both the default (0.5) and the optimal threshold: confusion matrix, precision, recall, accuracy and classification report |
| `confusion_matrix_rf.png` | Confusion matrix at the optimal threshold |
| `roc_curve_rf.png` | ROC curve |
| `pr_curve_rf.png` | Precision-recall curve |
| `probability_hist_rf.png` | Predicted planet probabilities for each true class |
| `tess_rf_model.joblib` | The trained model |
| `rf_optimal_threshold.npy` | The optimal threshold |

**CNN** (`CNN/`):

| File | Content |
|---|---|
| `report_CNN.txt` | Optimal threshold with true and false positive rates, area under the ROC curve, accuracy at 0.5 and at the optimal threshold, classification report, prediction distribution |
| `confusion_matrix_final.png` | Confusion matrix at the optimal threshold |
| `training_history_final.png` | Loss, accuracy, AUC and recall during training |
| `sample_lightcurves_predictions.png` | Example test light curves with true and predicted labels |
| `tess_model_final.keras` | The trained model |
| `best_model_final.keras` | Checkpoint with the best validation AUC |
| `optimal_threshold.npy` | The optimal threshold |

## Input file format

The input file is a YAML file with one section per analysis: `transit` for `--transit` and `detection` for `-d`, as described above.

## Development

Run the tests and style checks:

```bash
pytest
ruff check .
```

Build the documentation with `make -C docs html`.

## License

GNU General Public License v3.0, see `LICENSE`.

## Acknowledgements

The `daneel` package and the course material are by Tiziano Zingales (tiziano.zingales@unipd.it). Course documentation: <https://tiziano1590.github.io/comp_astro_26/>.
