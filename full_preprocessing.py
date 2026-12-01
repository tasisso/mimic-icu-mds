"""Build the study data from MIMIC-IV and the MIMIC-IV waveform database (settings: config/data/v1.yaml).

    python full_preprocessing.py                  # everything below
    python full_preprocessing.py --folds-only     # only rewrite the split/fold columns of static.parquet
    python full_preprocessing.py --download-path /path/to/mimic4wdb/0.1.0/waves   # or 'none' to stream from PhysioNet
    python full_preprocessing.py --source bigquery   # clinical tables from the dataset/sql queries on BigQuery, not data/*.csv.gz

Writes to paths.out (data/):
    hdf5/p<subject>_<record>.h5   one file per recording: one float32 dataset per channel of waveforms.coi that has data,
                                  resampled to resample_fs, NaN where missing; chunk k = window k (window_sec long)
    windows.parquet               one row per window: record_id, chunk_id, the standardized rate of every drug of
                                  ehr_utils.DRUGS and neq (0 = not infused), and one bool column per drug group
    static.parquet                one row per recording: ids, h5_path, start_time, n_windows, channels (JSON list of the
                                  channels in its h5 file), stay order, demographics, icd_codes (JSON list of ICD-10 codes)
                                  and the subject folds fold_medication / fold_lab / fold_icd
    lab_events.parquet            one row per blood draw: hadm_id, draw_id, charttime, value and _abnormal flag per lab
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ehr_utils import (DRUG_GROUPS, DRUGS, LAB_COLUMNS, LABS, STAY_COLUMNS, drugs_in, norepinephrine_equivalent,
                           standardize_rate, group_ethnicity, get_client, run_query, window_rates)
from waveform_utils import extract_metadata, record_dir_for, write_record_h5

ROOT = Path(__file__).resolve().parent

def load_config(path):
    """Read a YAML config file into a dict."""
    with open(path) as f:
        return yaml.safe_load(f)

def icu_stays(subject_ids, query=None):
    """ICU stays of the subjects with the stay order and demographics of static.parquet (STAY_COLUMNS), from the csv files,
    or from dataset/sql/icustay_detail.sql when `query` is given (see main)."""
    if query is not None:
        df_stays = query('icustay_detail.sql', subject_ids=subject_ids)
    else:
        df_icustays = pd.read_csv('data/icustays.csv.gz', parse_dates=['intime', 'outtime'])
        df_icustays['icustay_seq'] = df_icustays.groupby('hadm_id')['intime'].rank(method='dense').astype(int)
        df_icustays['first_icu_stay'] = df_icustays['icustay_seq'] == 1

        # Admission/demographic information; the admissions are ranked among the subject's admissions with an ICU stay
        df_patients = pd.read_csv('data/patients.csv.gz')
        df_admissions = pd.read_csv('data/admissions.csv.gz', parse_dates=['admittime', 'dischtime'])
        df_admissions['hospstay_seq'] = (df_admissions[df_admissions['hadm_id'].isin(df_icustays['hadm_id'])]
                                         .groupby('subject_id')['admittime'].rank(method='dense').astype('Int64'))
        df_admissions['first_hosp_stay'] = df_admissions['hospstay_seq'] == 1

        df_stays = (df_icustays[df_icustays['subject_id'].isin(set(subject_ids))].rename(columns={'intime': 'icu_intime', 'outtime': 'icu_outtime'})
                    .merge(df_admissions[['hadm_id', 'admittime', 'race', 'hospstay_seq', 'first_hosp_stay']], on='hadm_id', how='inner')
                    .merge(df_patients[['subject_id', 'gender', 'anchor_age', 'anchor_year']], on='subject_id', how='inner'))
        admission_age = df_stays['anchor_age'] + (df_stays['admittime'].dt.year - df_stays['anchor_year'])
        df_stays['age_grouped'] = pd.cut(admission_age, bins=[-np.inf, 45, 55, 65, 75, np.inf], labels=['<46', '46-55', '56-65', '66-75', '76+']).astype(str)
        df_stays['ethnicity_grouped'] = group_ethnicity(df_stays['race'])
    return df_stays[STAY_COLUMNS].astype({'subject_id': 'int64', 'hadm_id': 'Int64', 'stay_id': 'int64', 'icustay_seq': 'int64',
                                          'first_icu_stay': bool, 'hospstay_seq': 'Int64', 'first_hosp_stay': bool})


def load_cohort(wf, query=None):
    """PhysioNet recording headers matched to ICU stays and admissions -> (meta, df_filtered_icu)."""
    # ------------------ PhysioNet headers ------------------
    # Collect subject_ids and timestamps from PhysioNet waveform headers
    meta = extract_metadata(f"{wf['database']}/{wf['version'].lstrip('v')}", download_path=wf.get('download_path') or None)
    meta = meta[meta['sig_len'] / meta['fs'] >= wf['min_recording_hrs'] * 3600].reset_index(drop=True) #config min hrs check
    print(f"PhysioNet metadata: {len(meta):,} records with >= {wf['min_recording_hrs']} hours")

    # ------------------ ICU stays ------------------
    # Identify recordings occuring within documented icustay intime/outtime
    df_filtered_icu = (meta[['record_id', 'subject_id', 'hadm_id', 'start_record', 'end_record']].assign(hadm_id=meta['hadm_id'].astype('Int64'))
                       .merge(icu_stays(meta['subject_id'].unique(), query), on=['subject_id', 'hadm_id'], how='inner'))
    df_filtered_icu['waveform_overlap_hrs'] = (df_filtered_icu[['end_record', 'icu_outtime']].min(axis=1)
                                               - df_filtered_icu[['start_record', 'icu_intime']].max(axis=1)).dt.total_seconds() / 3600
    df_filtered_icu = df_filtered_icu[df_filtered_icu['waveform_overlap_hrs'] >= wf['min_recording_hrs']].reset_index(drop=True) #config min hrs check
    return meta, df_filtered_icu


def diagnoses_by_admission(df_filtered_icu, query=None):
    """-> icd_codes: JSON list of the ICD-10 codes of every admission (Series indexed by hadm_id), from the csv files or,
    when `query` is given, dataset/sql/diagnoses.sql."""
    # ------------------ ICD Diagnoses ------------------
    if query is not None:
        df_icd_codes = query('diagnoses.sql', subject_ids=df_filtered_icu['subject_id'], hadm_ids=df_filtered_icu['hadm_id'])
        return df_icd_codes.astype({'hadm_id': 'int64'}).set_index('hadm_id')['icd_codes']
    df_diagnoses = pd.read_csv('data/diagnoses_icd.csv.gz', usecols=['subject_id', 'hadm_id', 'seq_num', 'icd_code', 'icd_version'])
    df_d_icd_diagnoses = pd.read_csv('data/d_icd_diagnoses.csv.gz', usecols=['icd_code', 'icd_version', 'long_title'])

    df_diagnoses = df_diagnoses[df_diagnoses['hadm_id'].isin(df_filtered_icu['hadm_id'])]
    df_diagnoses, df_d_icd_diagnoses = [d.assign(icd_code=d['icd_code'].str.strip()) for d in (df_diagnoses, df_d_icd_diagnoses)]
    df_diagnoses = df_diagnoses.merge(df_d_icd_diagnoses, on=['icd_code', 'icd_version'], how='left')
    print(f"ICD diagnoses: {len(df_diagnoses):,} for {df_diagnoses['hadm_id'].nunique():,} of {df_filtered_icu['hadm_id'].nunique():,} admissions, "
          f"{(df_diagnoses['icd_version'] != 10).sum():,} not ICD-10 (no phenotypes)")

    # One row per admission: JSON list of its ICD-10 codes (ordered by seq_num); the phenotypes are derived from it (ehr_utils.phenotypes_from_static)
    df_icd_codes = (df_diagnoses[df_diagnoses['icd_version'] == 10].sort_values(['hadm_id', 'seq_num']).groupby('hadm_id')['icd_code']
                    .apply(lambda codes: json.dumps(list(codes))).rename('icd_codes'))
    return df_icd_codes


def medication_intervals(df_filtered_icu, query=None):
    """Per stay, the intervals between titration changes with the standardized rate of every drug (and neq) on each -> df_drips,
    from the csv files or, when `query` is given, dataset/sql/drips.sql."""
    # ------------------ Input events ------------------
    if query is not None:
        df_drips = query('drips.sql', stay_ids=df_filtered_icu['stay_id'])
        return df_drips[['stay_id', 'starttime', 'endtime', *DRUGS, 'neq']].astype({'stay_id': 'int64', **{c: float for c in [*DRUGS, 'neq']}})
    df_inputevents = pd.read_csv('data/inputevents.csv.gz', parse_dates=['starttime', 'endtime'])
    df_inputevents = df_inputevents[df_inputevents['stay_id'].isin(df_filtered_icu['stay_id'])]

    # Keep the titration rows of the drugs of interest, with the rate standardized to mcg/kg/min (units/min for unit-based drugs)
    itemid_to_drug = {itemid: drug for drug, d in DRUGS.items() for itemid in d['itemids']}
    df_inputevents = df_inputevents[(df_inputevents['ordercategoryname'] == '01-Drips') & df_inputevents['itemid'].isin(itemid_to_drug)].copy()
    df_inputevents['drug'] = df_inputevents['itemid'].map(itemid_to_drug)
    df_inputevents['rate'] = standardize_rate(df_inputevents['rate'], df_inputevents['rateuom'], df_inputevents['patientweight'])
    df_inputevents = df_inputevents[df_inputevents['rate'].notna()]

    # Per stay, collect unique intervals between consecutive start/end times of any titration, so the set of running infusions is constant
    bounds = (pd.concat([df_inputevents[['stay_id', c]].set_axis(['stay_id', 'time'], axis=1) for c in ('starttime', 'endtime')])
              .drop_duplicates().sort_values(['stay_id', 'time']))
    bounds['endtime'] = bounds.groupby('stay_id')['time'].shift(-1)
    df_drips = bounds.rename(columns={'time': 'starttime'}).dropna(subset=['endtime']).reset_index(drop=True)

    # One rate column per drug: the highest rate among its titrations that cover the interval (NaN = not infusing)
    for drug in DRUGS:
        titrations = df_inputevents.loc[df_inputevents['drug'] == drug, ['stay_id', 'starttime', 'endtime', 'rate']]
        m = df_drips.merge(titrations, on='stay_id', how='left', suffixes=('', '_drug'))
        covered = (m['starttime'] >= m['starttime_drug']) & (m['endtime'] <= m['endtime_drug'])
        rate = m['rate'].where(covered).groupby([m['stay_id'], m['starttime'], m['endtime']]).max()
        df_drips = df_drips.merge(rate.rename(drug).reset_index(), on=['stay_id', 'starttime', 'endtime'], how='left')
    df_drips['neq'] = norepinephrine_equivalent(df_drips)
    return df_drips


def write_lab_events(df_filtered_icu, out_dir, chunksize=5_000_000, query=None):
    """lab_events.parquet: one row per unique blood draw (hadm_id, charttime) with its lab values and abnormal flags, from
    the csv files or, when `query` is given, dataset/sql/labs.sql."""
    # ------------------ Lab events ------------------
    if query is not None:
        df_labevents = query('labs.sql', subject_ids=df_filtered_icu['subject_id'], hadm_ids=df_filtered_icu['hadm_id'])
        abnormal = [c for c in LAB_COLUMNS if c.endswith('_abnormal')]
        df_labevents = (df_labevents[['hadm_id', 'draw_id', 'charttime', *LAB_COLUMNS]]
                        .astype({'hadm_id': 'int64', 'draw_id': 'int64', **{c: float for c in LAB_COLUMNS if c not in abnormal}, **{c: 'Int64' for c in abnormal}}))
        df_labevents.to_parquet(out_dir / 'lab_events.parquet', index=False)
        print(f"{len(df_labevents):,} lab draws from {df_labevents['hadm_id'].nunique()} admissions written to {out_dir}")
        return
    # The full table has ~158M rows, so it is read in chunks and only the cohort's rows of the wanted labs are kept
    df_d_labitems = pd.read_csv('data/d_labitems.csv.gz', usecols=['itemid', 'label', 'fluid', 'category'])
    df_d_labitems = df_d_labitems[(df_d_labitems['fluid'] == 'Blood') & pd.MultiIndex.from_frame(df_d_labitems[['category', 'label']]).isin(list(LABS))]
    subjects, admissions, items = set(df_filtered_icu['subject_id']), set(df_filtered_icu['hadm_id']), set(df_d_labitems['itemid'])
    kept, n_read = [], 0
    for chunk in pd.read_csv('data/labevents.csv.gz', parse_dates=['charttime'], chunksize=chunksize,
                             usecols=['labevent_id', 'subject_id', 'hadm_id', 'itemid', 'charttime', 'valuenum', 'flag']):
        kept.append(chunk[chunk['subject_id'].isin(subjects) & chunk['hadm_id'].isin(admissions) & chunk['itemid'].isin(items)])
        n_read += len(chunk)
        print(f"  labevents: {n_read:,} rows read, {sum(len(k) for k in kept):,} kept", flush=True)
    df_labevents = pd.concat(kept, ignore_index=True)

    df_labevents = df_labevents.merge(df_d_labitems, on='itemid', how='inner')
    df_labevents['abnormal'] = (df_labevents['flag'] == 'abnormal').astype(int)
    df_labevents = (df_labevents.sort_values(['itemid', 'labevent_id'], ascending=[True, False])
                    .drop_duplicates(['hadm_id', 'charttime', 'label']))
    alias = {label: a for (_, label), a in LABS.items()}

    # One row per draw (admission, charttime) with a value and an _abnormal flag per lab
    df_labevents = pd.concat([df_labevents.pivot(index=['hadm_id', 'charttime'], columns='label', values='valuenum').rename(columns=alias),
                              df_labevents.pivot(index=['hadm_id', 'charttime'], columns='label', values='abnormal').rename(columns=lambda l: f'{alias[l]}_abnormal')],
                             axis=1).reindex(columns=LAB_COLUMNS).rename_axis(columns=None).reset_index()
    abnormal = [c for c in df_labevents if c.endswith('_abnormal')]
    df_labevents['hadm_id'] = df_labevents['hadm_id'].astype('int64')
    df_labevents[abnormal] = df_labevents[abnormal].astype('Int64')          # 1 = flagged abnormal, 0 = measured and not flagged, <NA> = lab not measured in the draw
    df_labevents.insert(1, 'draw_id', np.arange(len(df_labevents))) # pivot is sorted by hadm_id, charttime
    df_labevents.to_parquet(out_dir / 'lab_events.parquet', index=False)
    print(f"{len(df_labevents):,} lab draws from {df_labevents['hadm_id'].nunique()} admissions written to {out_dir}")


def write_waveforms(df_filtered_icu, meta, df_drips, df_icd_codes, wf, out_dir):
    """HDF5 per recording, windows.parquet (drug rates and groups per window) and static.parquet (one row per recording)."""
    window_sec = wf['window_sec']
    rate_cols = list(DRUGS) + ['neq']
    meds_by_stay = {stay_id: g for stay_id, g in df_drips.groupby('stay_id')}

    download_path = wf.get('download_path') or None
    fs = wf['resample_fs']
    meta_by_record = meta.set_index('record_id')

    # Each recording's results are saved in _cache/records/ as soon as its HDF5 file is written and concatenated after the
    # loop, so a stopped run keeps its finished records (a rerun reuses them). The folder is deleted once windows.parquet and
    # static.parquet are written, so the next run recomputes every recording.
    cache_dir = out_dir / '_cache' / 'records'
    cache_dir.mkdir(parents=True, exist_ok=True)

    window_frames, recordings = [], []
    for i, r in enumerate(df_filtered_icu.itertuples(), 1):
        m = meta_by_record.loc[r.record_id]
        if m['sig_len'] < m['fs'] * window_sec:
            print(f"Record {r.record_id} skipped, {m['sig_len'] / m['fs']:.1f} s is shorter than one {window_sec} s window")
            continue
        cache = cache_dir / f"{r.record_id}.pkl"
        if cache.exists():
            print(f"Record {r.record_id} ({i}/{len(df_filtered_icu)}) loaded from {cache.relative_to(out_dir)}")
            window_frame, recording = pd.read_pickle(cache)
            window_frames.append(window_frame)
            recordings.append(recording)
            continue
        h5_rel = f"hdf5/p{r.subject_id}_{r.record_id}.h5"      # relative to out_dir (data/), where the parquet files are written
        print(f"Record {r.record_id} ({i}/{len(df_filtered_icu)})")
        for stale in (out_dir / '_cache' / 'window_validity').glob(f"{Path(h5_rel).stem}_*.npy"):
            stale.unlink()                                       # validity cached from an earlier version of this h5 file
        n_chunks, channels = write_record_h5(out_dir / h5_rel, record_dir_for(m['subject_dir'], r.record_id, download_path), m['fs'], int(m['sig_len']),
                                   json.loads(m['seg_name']), json.loads(m['seg_len']), coi=wf['coi'], window_sec=window_sec, target_fs=fs,
                                   attrs={'record_id': int(r.record_id), 'subject_id': int(r.subject_id), 'hadm_id': int(r.hadm_id),
                                          'stay_id': int(r.stay_id), 'start_time': r.start_record.isoformat()},
                                   local=bool(download_path))
        n_windows = min(int(np.ceil((r.end_record - r.start_record).total_seconds() / window_sec)), n_chunks)
        k = np.arange(n_windows)
        starts = r.start_record + pd.to_timedelta(k * window_sec, unit='s')
        rates = window_rates(starts, window_sec, meds_by_stay.get(r.stay_id, df_drips.iloc[:0]), rate_cols)
        for g in DRUG_GROUPS:
            rates[g] = (rates[drugs_in(g)] > 0).any(axis=1)
        window_frame = pd.concat([pd.DataFrame({'record_id': r.record_id, 'chunk_id': k}), rates], axis=1)
        recording = {'record_id': r.record_id, 'subject_id': r.subject_id, 'hadm_id': r.hadm_id, 'stay_id': r.stay_id,
                     'h5_path': h5_rel, 'start_time': r.start_record, 'n_windows': n_windows,
                     'channels': json.dumps(channels),                      # channels stored in the h5 file (some non-NaN sample)
                     'icustay_seq': r.icustay_seq, 'first_icu_stay': r.first_icu_stay, 'hospstay_seq': r.hospstay_seq, 'first_hosp_stay': r.first_hosp_stay,
                     'age_grouped': r.age_grouped, 'ethnicity_grouped': r.ethnicity_grouped, 'gender': r.gender}
        pd.to_pickle((window_frame, recording), cache.with_suffix('.tmp'))
        cache.with_suffix('.tmp').replace(cache)            # renamed only when complete, so a stop never leaves a half-written cache
        window_frames.append(window_frame)
        recordings.append(recording)

    df_windows = pd.concat(window_frames, ignore_index=True)
    df_windows.to_parquet(out_dir / 'windows.parquet', index=False)
    df_static = (pd.DataFrame(recordings).astype({'hospstay_seq': 'Int64'})
                 .merge(df_icd_codes, left_on='hadm_id', right_index=True, how='left'))
    df_static['icd_codes'] = df_static['icd_codes'].fillna('[]')
    df_static.to_parquet(out_dir / 'static.parquet', index=False)
    print(f"{len(df_windows):,} windows from {df_windows['record_id'].nunique()} records written to {out_dir}")
    shutil.rmtree(cache_dir)
    print(f"per-recording cache {cache_dir.relative_to(out_dir)} deleted")


# ------------------ Fold assignment ------------------
'''One subject-level split per task, stored as fold_medication / fold_lab / fold_icd in static.parquet (fold f = test,
f + 1 = validation, the rest = training; dataset.dataset.fold_subjects). Every subject goes to one fold. A task is described
by a subjects x counts table: `units` (the task's units of the subject) and, per label L, `L_pos` / `L_neg` positive and
negative units (`L_subj` = 1 when the subject has a positive unit, medication only). The split starts from iterative
stratification (Sechidis et al. 2011) on "the subject has any" of every count column plus the vasoactive x ABP cells and a
long recording, then balance_folds moves and swaps subjects to even out the fold totals of every count column.'''


def stratified_folds(labels, n_folds, seed=0):
    """Fold of every row of the binary label matrix (DataFrame) by iterative stratification -> int array."""
    from skmultilearn.model_selection import IterativeStratification
    state = np.random.get_state()          # IterativeStratification draws from numpy's global generator
    np.random.seed(seed)
    try:
        folds = np.full(len(labels), -1)
        for k, (_, idx) in enumerate(IterativeStratification(n_splits=n_folds, order=1).split(np.zeros(len(labels)), labels.to_numpy())):
            folds[idx] = k
    finally:
        np.random.set_state(state)
    return folds


def balance_folds(totals, folds, n_folds, weights, steps, seed, min_target):
    """Move / swap subjects between folds while the weighted squared deviation of the fold totals of `totals` (subjects x
    columns) from the mean fold, relative to max(mean fold total, min_target), goes down or stays equal -> new fold array."""
    cols = [c for c in totals.columns if totals[c].sum() > 0]
    X, w = totals[cols].to_numpy(float), np.array([weights[c] for c in cols], float)
    target = X.sum(0) / n_folds
    scale = np.maximum(target, min_target)
    folds, rng = np.asarray(folds).copy(), np.random.default_rng(seed)
    fold_totals = np.stack([X[folds == k].sum(0) for k in range(n_folds)])

    def cost(t):
        """Weighted squared deviation of the fold totals `t` from the target, relative to the scale."""
        return float((w * ((t - target) / scale) ** 2).sum())

    best = cost(fold_totals)
    for _ in range(steps):
        i = rng.integers(len(X))
        a = folds[i]
        if rng.random() < 0.5:                      # move subject i to another fold
            b, j = rng.integers(n_folds), None
            if a == b:
                continue
            t = fold_totals.copy()
            t[a] -= X[i]
            t[b] += X[i]
        else:                                       # swap subject i with a subject j of another fold
            j = rng.integers(len(X))
            b = folds[j]
            if a == b:
                continue
            t = fold_totals.copy()
            t[a] += X[j] - X[i]
            t[b] += X[i] - X[j]
        c = cost(t)
        if c <= best:
            best, fold_totals = c, t
            folds[i] = b
            if j is not None:
                folds[j] = a
    return folds


def task_counts(windows, static, lab_events, out_dir, length_quantile):
    """(base, {task: counts}): base = the five stratification labels per subject (vasoactive x ABP cells, long recording =
    more windows than the length_quantile of the subjects);
    counts = the subjects x counts table of medication (units = usable windows, labels = drug groups), lab (units = draws
    with a usable window in the lookback, labels = the labs, abnormal = positive) and icd (units = admissions with a usable
    window, labels = the ICD-10 phenotypes)."""
    from dataset.dataset import WaveformWindowDataset, h5_validation, make_units
    from ehr_utils import phenotypes_from_static
    keep, present = h5_validation(static, out_dir)(windows)
    s = static.drop_duplicates('record_id').set_index('record_id')
    subject = windows['record_id'].map(s['subject_id']).rename('subject_id')
    n_windows = windows.groupby(subject).size()
    v, a = windows['vasoactive'].groupby(subject).any(), present['ABP'].groupby(subject).any()
    base = pd.DataFrame({'vasoactive_abp': v & a, 'vasoactive_no_abp': v & ~a, 'no_vasoactive_abp': ~v & a, 'no_vasoactive_no_abp': ~v & ~a,
                         'long_recording': n_windows > n_windows.quantile(length_quantile)}).astype(int)

    med = windows.loc[keep, DRUG_GROUPS].astype(int).groupby(subject[keep]).sum().add_suffix('_pos')
    med.insert(0, 'units', subject[keep].groupby(subject[keep]).size())
    for g in DRUG_GROUPS:
        med[f'{g}_neg'] = med['units'] - med[f'{g}_pos']
        med[f'{g}_subj'] = (med[f'{g}_pos'] > 0).astype(int)

    names = [c[:-len('_abnormal')] for c in lab_events if c.endswith('_abnormal')]
    u = make_units('lab', WaveformWindowDataset(windows, static, out_dir), static, names, lab_events)
    observed, positive = u['observed'], u['observed'] & (u['y'] == 1)
    lab = pd.concat([pd.DataFrame(positive.astype(int), columns=[f'{n}_pos' for n in names]),
                     pd.DataFrame((observed & ~positive).astype(int), columns=[f'{n}_neg' for n in names])], axis=1).groupby(u['subject_id']).sum()
    lab.insert(0, 'units', pd.Series(u['subject_id']).value_counts())

    adm = s.loc[windows.loc[keep, 'record_id'].unique()].drop_duplicates('hadm_id').set_index('hadm_id')
    phenotypes = phenotypes_from_static(static)
    adm = adm[adm.index.isin(phenotypes.index)]
    icd = phenotypes.loc[adm.index].astype(int).groupby(adm['subject_id']).sum().add_suffix('_pos')
    icd.insert(0, 'units', adm.groupby('subject_id').size())
    for p in phenotypes.columns:
        icd[f'{p}_neg'] = icd['units'] - icd[f'{p}_pos']
    return base, {'medication': med, 'lab': lab, 'icd': icd}


def task_folds(counts, base, n_folds, seed, steps, min_target):
    """Folds for the subjects of one task's counts -> Series (index subject_id, values 0..n_folds-1)."""
    base = base.loc[counts.index]
    cols = [c for c in counts if c.endswith(('_pos', '_neg', '_subj'))]
    binary = pd.concat([base, (counts[cols] > 0).astype(int)], axis=1)
    init = stratified_folds(binary.loc[:, binary.sum() > 0], n_folds, seed)
    totals = pd.concat([counts[['units'] + cols], base, pd.Series(1, index=counts.index, name='subjects')], axis=1)
    weights = {c: 1 for c in totals} | {'units': 4, 'subjects': 4}
    folds = balance_folds(totals, init, n_folds, weights, steps, seed, min_target)
    return pd.Series(folds, index=counts.index.rename('subject_id'), name='fold')


def write_folds(out_dir, n_folds, seed, steps, min_target, length_quantile):
    """Add the columns fold_medication / fold_lab / fold_icd to static.parquet (nullable Int64, <NA> for a subject the task does
    not cover), from windows.parquet, static.parquet, lab_events.parquet and the h5 files in out_dir. The arguments are the
    `folds` section of the data config."""
    windows, static = pd.read_parquet(out_dir / 'windows.parquet'), pd.read_parquet(out_dir / 'static.parquet')
    base, counts = task_counts(windows, static, pd.read_parquet(out_dir / 'lab_events.parquet'), out_dir, length_quantile)
    for task, c in counts.items():
        folds = task_folds(c, base, n_folds, seed, steps, min_target)
        static[f'fold_{task}'] = static['subject_id'].map(folds).astype('Int64')
        sizes = pd.DataFrame({'subjects': folds.value_counts(), 'units': c['units'].groupby(folds).sum()}).sort_index().T
        print(f"fold_{task}: {len(folds)} subjects\n{sizes.to_string()}")
    static.to_parquet(out_dir / 'static.parquet', index=False)
    print(f"fold columns written to {out_dir / 'static.parquet'}")


def bigquery_query(bq):
    """query(sql_file, **ids) running dataset/sql/<sql_file> on physionet-data with the config's bigquery section; the
    client signs in on the first query."""
    client = None

    def query(sql_file, **array_params):
        nonlocal client
        client = client or get_client(bq['project'])
        return run_query(client, sql_file, array_params=array_params, template_params={'version': bq['version']},
                         max_gb=bq.get('max_gb', 50))
    return query


def main(config='config/data/v1.yaml', folds_only=False, download_path=None, source=None):
    """Run the whole preprocessing with the data config at `config` (relative to the repository root), or only the fold
    assignment when folds_only. download_path, when given, replaces waveforms.download_path of the config ('none' = stream
    from PhysioNet). source, when given, replaces the config's source of the clinical tables: 'csv' = data/*.csv.gz,
    'bigquery' = the dataset/sql queries on physionet-data (bigquery section of the config).
    """
    cfg = load_config(ROOT / config)
    wf = cfg['waveforms']
    if download_path is not None:
        wf['download_path'] = None if download_path.lower() == 'none' else download_path
    source = source or cfg.get('source', 'csv')
    if source not in ('csv', 'bigquery'):
        raise ValueError(f"source must be 'csv' or 'bigquery', got {source!r}")
    query = bigquery_query(cfg['bigquery']) if source == 'bigquery' else None
    out_dir = ROOT / cfg['paths']['out']
    out_dir.mkdir(parents=True, exist_ok=True)

    if not folds_only:
        print(f"Clinical tables from {'BigQuery physionet-data.mimiciv_' + cfg['bigquery']['version'] if query else 'data/*.csv.gz'}")
        meta, df_filtered_icu = load_cohort(wf, query)
        df_icd_codes = diagnoses_by_admission(df_filtered_icu, query)
        df_drips = medication_intervals(df_filtered_icu, query)
        write_lab_events(df_filtered_icu, out_dir, query=query)
        write_waveforms(df_filtered_icu, meta, df_drips, df_icd_codes, wf, out_dir)
    write_folds(out_dir, **cfg['folds'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config/data/v1.yaml', help='data config, relative to the repository root')
    parser.add_argument('--folds-only', action='store_true', help='only (re)write the fold columns of static.parquet from the existing outputs')
    parser.add_argument('--download-path', default=None,
                        help="local copy of the mimic4wdb 'waves' folder, overrides waveforms.download_path; 'none' streams from PhysioNet")
    parser.add_argument('--source', choices=['csv', 'bigquery'], default=None,
                        help="clinical tables from data/*.csv.gz or the dataset/sql queries on BigQuery; overrides the config's source")
    args = parser.parse_args()
    main(args.config, args.folds_only, args.download_path, args.source)
