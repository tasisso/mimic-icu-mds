#!/usr/bin/env bash
# Run the full preprocessing (full_preprocessing.py) from the repository root, with a log file.
#
# Usage:
#   scripts/preprocess.sh                              # everything, settings from config/data/v1.yaml
#   scripts/preprocess.sh --waves /path/to/waves       # read waveforms from a local copy of mimic4wdb/0.1.0/waves
#   scripts/preprocess.sh --stream                     # stream waveforms from PhysioNet with wfdb
#   scripts/preprocess.sh --bigquery                   # clinical tables from the dataset/sql queries on BigQuery, not data/*.csv.gz
#   scripts/preprocess.sh --folds-only                 # only rewrite fold_medication / fold_lab / fold_icd
#   scripts/preprocess.sh --config config/data/v1.yaml
#
# Options:
#   -c, --config PATH    data config, relative to the repository root (default: config/data/v1.yaml)
#   -w, --waves PATH     local mimic4wdb 'waves' folder (overrides waveforms.download_path)
#   -s, --stream         stream the waveform records from PhysioNet (overrides waveforms.download_path)
#   -b, --bigquery       read the clinical tables from BigQuery (bigquery section of the config) instead of the csv files in data/
#                        (the default); the csv check is skipped
#   -f, --folds-only     skip extraction, recompute the subject folds from the existing outputs in data/
#       --skip-check     do not check for the MIMIC-IV clinical tables first
#   -h, --help           show this help
#
# Environment:
#   CONDA_ENV            conda environment to activate when it is not active (default: mimic-iv)
#   PYTHON               interpreter to use (default: python)
#
# The log is written to logs/preprocess_<timestamp>.log. A stopped run can be restarted with the same command:
# finished recordings are cached in data/_cache/records and reused.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="config/data/v1.yaml"
DOWNLOAD_PATH=""
SOURCE="csv"
FOLDS_ONLY=0
CHECK=1

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }

while (( $# )); do
    case "$1" in
        -c|--config)   CONFIG="${2:?--config needs a path}"; shift 2 ;;
        -w|--waves)    DOWNLOAD_PATH="${2:?--waves needs a path}"; shift 2 ;;
        -s|--stream)   DOWNLOAD_PATH="none"; shift ;;
        -b|--bigquery) SOURCE="bigquery"; shift ;;
        -f|--folds-only) FOLDS_ONLY=1; shift ;;
        --skip-check)  CHECK=0; shift ;;
        -h|--help)     usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; echo "Run $0 --help for usage." >&2; exit 2 ;;
    esac
done

cd "$ROOT"     # full_preprocessing.py reads data/*.csv.gz relative to the working directory

# Activate the conda environment when it is not already active.
CONDA_ENV="${CONDA_ENV:-mimic-iv}"
if [[ "${CONDA_DEFAULT_ENV:-}" != "$CONDA_ENV" ]] && command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV" || { echo "Could not activate conda env '$CONDA_ENV'. Create it with: conda env create -f environment.yml" >&2; exit 1; }
fi
PYTHON="${PYTHON:-python}"

[[ -f "$CONFIG" ]] || { echo "Config not found: $CONFIG" >&2; exit 1; }
if [[ -n "$DOWNLOAD_PATH" && "$DOWNLOAD_PATH" != "none" && ! -d "$DOWNLOAD_PATH" ]]; then
    echo "Waveform folder not found: $DOWNLOAD_PATH" >&2; exit 1
fi

if (( FOLDS_ONLY )); then
    for f in windows.parquet static.parquet lab_events.parquet; do
        [[ -f "data/$f" ]] || { echo "--folds-only needs data/$f from a full run." >&2; exit 1; }
    done
elif [[ "$SOURCE" == "bigquery" ]]; then
    echo "Clinical tables from BigQuery: skipping the csv check."
elif (( CHECK )); then
    echo "Checking MIMIC-IV clinical tables..."
    "$ROOT/scripts/check_data.sh" "$ROOT/data"
fi

args=(--config "$CONFIG")
(( FOLDS_ONLY )) && args+=(--folds-only)
[[ -n "$DOWNLOAD_PATH" ]] && args+=(--download-path "$DOWNLOAD_PATH")
args+=(--source "$SOURCE")      # the wrapper decides the source, whatever the config says

mkdir -p logs
LOG="logs/preprocess_$(date +%Y%m%d_%H%M%S).log"
echo "Running: $PYTHON full_preprocessing.py ${args[*]}"
echo "Log: $LOG"
start=$(date +%s)
set +e
PYTHONUNBUFFERED=1 "$PYTHON" full_preprocessing.py "${args[@]}" 2>&1 | tee "$LOG"
status=${PIPESTATUS[0]}
set -e
elapsed=$(( $(date +%s) - start ))
if (( status == 0 )); then
    printf 'Done in %dh %02dm. Outputs are in data/.\n' $((elapsed / 3600)) $((elapsed % 3600 / 60)) | tee -a "$LOG"
else
    echo "full_preprocessing.py failed with exit code $status; see $LOG" >&2
fi
exit "$status"
