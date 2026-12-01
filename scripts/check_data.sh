#!/usr/bin/env bash
# Check that the MIMIC-IV clinical tables needed by full_preprocessing.py are in data/.
#
# Usage: scripts/check_data.sh [DATA_DIR]      (default: data/ at the repository root)
# Exits 1 and lists what is missing when a file is not there.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${1:-$ROOT/data}"

HOSP=(patients.csv.gz admissions.csv.gz diagnoses_icd.csv.gz d_icd_diagnoses.csv.gz labevents.csv.gz d_labitems.csv.gz)
ICU=(icustays.csv.gz inputevents.csv.gz)

missing=()
for f in "${HOSP[@]}" "${ICU[@]}"; do
    if [[ -f "$DATA_DIR/$f" ]]; then
        printf '  ok       %s\n' "$f"
    else
        printf '  MISSING  %s\n' "$f"
        missing+=("$f")
    fi
done

if (( ${#missing[@]} )); then
    echo
    echo "Missing ${#missing[@]} file(s) in $DATA_DIR."
    echo "Download them from MIMIC-IV v2.2 on PhysioNet (credentialed access):"
    echo "  hosp: ${HOSP[*]}"
    echo "  icu:  ${ICU[*]}"
    exit 1
fi
echo "All MIMIC-IV clinical tables found in $DATA_DIR."
