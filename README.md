## Setup

```bash
conda env create -f environment.yml
```
```bash
conda activate mimic-iv
```

## Data

Both datasets need credentialed PhysioNet access.

### MIMIC-IV clinical tables (v2.2)

Download the following files and place them under `data/`:

- From MIMIC-IV hosp: patients.csv.gz, admissions.csv.gz, diagnoses_icd.csv.gz, d_icd_diagnoses.csv.gz, labevents.csv.gz, d_labitems.csv.gz
- From MIMIC-IV icu: icustays.csv.gz, inputevents.csv.gz

### MIMIC-IV Waveform Database (v0.1.0)

The recordings come from the [MIMIC-IV Waveform Database](https://physionet.org/content/mimic4wdb/0.1.0/) (`mimic4wdb`).
Set `waveforms.download_path` in `config/data/v1.yaml`:
- to the `waves/` folder of a local copy, or
- to `null`, which streams the records from PhysioNet with `wfdb`. 

### Preprocessing

```bash
python full_preprocessing.py
```

It reads `config/data/v1.yaml` and writes to `data/`:

| Output | Contents |
|---|---|
| `hdf5/p<subject>_<record>.h5` | one file per recording; one float32 dataset per channel of `waveforms.coi` that has data, resampled to 125 Hz, chunk k = window k |
| `windows.parquet` | one row per 60 s window: the standardized rate of every drug and `neq`, and one flag per drug group |
| `static.parquet` | one row per recording: ids, start time, channels, demographics, ICD-10 codes and the subject per-task folds `fold_medication`, `fold_lab`, `fold_icd` |
| `lab_events.parquet` | one row per unique blood draw: value and abnormal flag per label |


```

## Experiments

All experiments run through `train.py`. Each config in `config/experiments/` extends `_base.yaml`, and any setting can be overridden with `--set section.key=value`.

### Multi-subject: one model across subjects

Each task runs 5-fold cross-validation over subjects.

| Task | Command | Unit / target | Metric |
|---|---|---|---|
| Medication | `python train.py --task medication` | one window / 6 infusion categories | within-subject AUROC |
| Lab | `python train.py --task lab` | one blood draw (its 60 lookback windows) / 34 label abnormal flags | AUROC over draws, vs a demographics baseline |
| ICD | `python train.py --task icd` | one admission / 31 ICD-10 phenotypes | AUROC over admissions, vs a demographics baseline |

### Single-subject: one model per patient

A CNN per patient, trained on 5 contiguous time blocks with a 30-window gap, against a time-only 1-NN, for the patients with windows both on and off the drug:

```bash
python main.py --task medication --config config/experiments/single_vasoactive.yaml
```
```bash
python main.py --task medication --config config/experiments/single_norepinephrine.yaml
```

```

## Output

Results go to `runs/<mode>/<task>` (`train.out`, `{mode}` = `train.mode`):

