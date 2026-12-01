# MIMIC-ICU-MDS

Bedside ICU waveforms linked to the MIMIC-IV record. The pipeline cuts PLETH, ECG lead II and arterial blood pressure (ABP) recordings from the MIMIC-IV Waveform Database into 60-second windows, aligns them with the clinical tables, and trains 1-D CNNs to predict from the signal alone:

- **Medication**: which of 6 infusion groups (vasoactive, sedative, anticoagulant, antihypertensive, antiarrhythmic, diuretic) is running in a window
- **Lab**: which of 34 blood tests come back abnormal at a blood draw
- **ICD**: which of 31 ICD-10 phenotypes an admission carries

| | |
|---|---|
| Waveforms | MIMIC-IV Waveform Database v0.1.0, resampled to 125 Hz |
| Clinical data | MIMIC-IV v2.2 (hosp, icu) |
| Unit of signal | 60 s window, 10 channels written, PLETH / II / ABP used for training |
| Evaluation | 5-fold cross-validation split by subject, subject-bootstrap 95% intervals |

## Contents

- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Data](#data)
- [Preprocessing](#preprocessing)
- [Experiments](#experiments)
- [Output](#output)

## Repository layout

```
├── full_preprocessing.py     # build the study data in data/ (cohort, waveforms, labels, folds)
├── main.py                   # train and evaluate one task
├── waveform_utils.py         # read WFDB records, resample, write one HDF5 file per recording
├── ehr_utils.py              # drug, lab and ICD-10 phenotype definitions; rate standardization; BigQuery client
├── dataset/
│   ├── dataset.py            # window and bag datasets, window quality checks, folds
│   ├── visualize.py          # interactive view of a recording: drug rates, flags, waveforms
│   └── sql/                  # Queries for --source bigquery, one per clinical table
├── models/base_cnn.py        # early-fusion CNN encoder and bag classifier
├── config/
│   ├── data/v1.yaml          # preprocessing settings
│   └── experiments/          # one config per experiment, all extending base.yaml
├── scripts/
│   ├── preprocess.sh         # run the preprocessing with checks and a log file
│   └── check_data.sh         # check that the MIMIC-IV tables are in data/
└── data/                     # inputs (MIMIC-IV .csv.gz) and outputs (parquet, hdf5)
```

## Setup

```bash
conda env create -f environment.yml
```
```bash
conda activate mimic-iv
```

## Data

Both datasets need credentialed PhysioNet access. Raw tables are ignored by git (`data/*.csv.gz`).

### MIMIC-IV clinical tables (v2.2)

The preprocessing reads the clinical tables either from downloaded csv files or from BigQuery. Choose with `source` in `config/data/v1.yaml`, or `--source csv|bigquery` on the command line, which overrides the config.

**Option 1: csv files** (`source: csv`, the default)

Download these files and place them under `data/`:

- From MIMIC-IV hosp: `patients.csv.gz`, `admissions.csv.gz`, `diagnoses_icd.csv.gz`, `d_icd_diagnoses.csv.gz`, `labevents.csv.gz`, `d_labitems.csv.gz`
- From MIMIC-IV icu: `icustays.csv.gz`, `inputevents.csv.gz`

Check that they are all there:

```bash
scripts/check_data.sh
```

**Option 2: BigQuery** (`source: bigquery`)

To avoid downloading full tables: the queries in `dataset/sql/` run on the `physionet-data` BigQuery project and return only the cohort's rows.

1. Get BigQuery access to MIMIC-IV through PhysioNet, for the Google account linked to your PhysioNet profile.
2. Set the `bigquery` section of `config/data/v1.yaml`:
3. Sign in on the first query. Application Default Credentials are used if present (`gcloud auth application-default login`); otherwise a browser sign-in opens and its token is cached in `~/.config/pydata/`, so later runs don't ask again.

Run with `scripts/preprocess.sh --bigquery` (see [Preprocessing](#preprocessing)), or `python full_preprocessing.py --source bigquery`.

### MIMIC-IV Waveform Database (v0.1.0)

The recordings come from the [MIMIC-IV Waveform Database](https://physionet.org/content/mimic4wdb/0.1.0/) (`mimic4wdb`). Point the preprocessing at a local copy of its `waves/` folder, or stream the records from PhysioNet with `wfdb`. Either set `waveforms.download_path` in `config/data/v1.yaml` (a path, or `null` to stream), or pass it to the script as shown below.

## Preprocessing

The script checks the inputs, activates the `mimic-iv` conda environment if needed, runs `full_preprocessing.py` from the repository root and writes a log to `logs/`.

```bash
scripts/preprocess.sh --waves /path/to/mimic4wdb/0.1.0/waves
```

With the clinical tables from BigQuery instead of the csv files:

```bash
scripts/preprocess.sh --bigquery --waves /path/to/mimic4wdb/0.1.0/waves
```

| Option | Effect |
|---|---|
| `-w, --waves PATH` | read waveforms from a local copy of `waves/` |
| `-s, --stream` | stream waveforms from PhysioNet |
| `-b, --bigquery` | read the clinical tables from BigQuery instead of the csv files in `data/` (the default); the csv check is skipped |
| `-f, --folds-only` | only recompute the subject folds from existing outputs |
| `-c, --config PATH` | data config (default `config/data/v1.yaml`) |
| `--skip-check` | skip the input check |

With neither `--waves` nor `--stream`, the path in the config is used. The script always reads the clinical tables from the csv files unless `-b` is given. A stopped run can be restarted with the same command: finished recordings are cached in `data/_cache/records` and reused. The script is a wrapper; `python full_preprocessing.py [--folds-only] [--download-path PATH] [--source csv|bigquery]` does the same work.

It writes to `data/`:

| Output | Contents |
|---|---|
| `hdf5/p<subject>_<record>.h5` | one file per recording; one float32 dataset per channel of `waveforms.coi` that has data, resampled to 125 Hz, chunk k = window k |
| `windows.parquet` | one row per 60 s window: the standardized rate of every drug and `neq` (norepinephrine equivalent), and one flag per drug group |
| `static.parquet` | one row per recording: ids, start time, channels, demographics, ICD-10 codes and the per-task subject folds `fold_medication`, `fold_lab`, `fold_icd` |
| `lab_events.parquet` | one row per unique blood draw: value and abnormal flag per lab |

## Experiments

All experiments run through `main.py`. Each config in `config/experiments/` extends `base.yaml`, and any setting can be overridden with `--set section.key=value`:

```bash
python main.py --task lab --set train.epochs=5
```

### Multi-subject: one model across subjects

Each task runs 5-fold cross-validation over subjects.

| Task | Command | Unit / target | Metric |
|---|---|---|---|
| Medication | `python main.py --task medication` | one window / 6 infusion categories | within-subject AUROC |
| Lab | `python main.py --task lab` | one blood draw (its 60 lookback windows) / 34 abnormal-flag labels | AUROC over draws, vs a demographics baseline |
| ICD | `python main.py --task icd` | one admission / 31 ICD-10 phenotypes | AUROC over admissions, vs a demographics baseline |

`--pool-only` re-pools folds that are already trained without training again.

### Single-subject: one model per patient

A CNN per patient, trained on 5 contiguous time blocks with a 30-window gap, against a time-only 1-NN, for the patients with windows both on and off the drug:

```bash
python main.py --task medication --config config/experiments/single_vasoactive.yaml
```
```bash
python main.py --task medication --config config/experiments/single_norepinephrine.yaml
```

### Dose regression

Regress the norepinephrine-equivalent rate instead of classifying infusions:

```bash
python main.py --task medication --config config/experiments/neq_regression.yaml
```

## Output

Results go to `runs/<mode>/<task>/`, where `<mode>` is `train.mode` (`multilabel` or `single`):

| File | Contents |
|---|---|
| `fold<k>/test_predictions.parquet` | per-unit test predictions of fold k |
| `fold<k>/best_joint.pt`, `history_joint.json` | best checkpoint and per-epoch validation scores |
| `pooled.json` | metrics over all folds with 95% subject-bootstrap intervals |
| `subject<id>/test_predictions.parquet` | single mode: out-of-fold predictions of one patient |

## Acknowledgements

`dataset/sql/icustay_detail.sql` and `dataset/sql/drips.sql` are adapted from [MIT-LCP/mimic-code](https://github.com/MIT-LCP/mimic-code) (MIT). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
