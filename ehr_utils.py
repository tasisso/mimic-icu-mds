"""Definitions of the EHR-derived features and labels (medications grouped by itemid, labs, ICD phenotypes) and the
helpers that standardize medication rates.

Used by the preprocessing (full_preprocessing.py) and the training code, so importing them does not run the preprocessing.
Which of these a given experiment trains on is chosen in config/experiments/*.yaml.
"""

import json

import numpy as np
import pandas as pd

# ---- Medications: drug label -> group and the MIMIC-IV inputevents itemids that count as that drug ----
DRUGS = {
    'dobutamine': dict(group='vasoactive', itemids=[221653]),
    'dopamine': dict(group='vasoactive', itemids=[221662]),
    'epinephrine': dict(group='vasoactive', itemids=[221289]),
    'norepinephrine': dict(group='vasoactive', itemids=[221906]),
    'phenylephrine': dict(group='vasoactive', itemids=[221749, 229630, 229632]),
    'vasopressin': dict(group='vasoactive', itemids=[222315]),
    'milrinone': dict(group='vasoactive', itemids=[221986]),
    'angiotensin_ii': dict(group='vasoactive', itemids=[229764, 229709]),

    'propofol': dict(group='sedative', itemids=[222168]),
    'dexmedetomidine': dict(group='sedative', itemids=[229420]),
    'fentanyl': dict(group='sedative', itemids=[225942]),
    'midazolam': dict(group='sedative', itemids=[221668]),
    'hydromorphone': dict(group='sedative', itemids=[221833]),
    'morphine': dict(group='sedative', itemids=[225154]),
    'ketamine': dict(group='sedative', itemids=[221712]),
    
    'heparin': dict(group='anticoagulant', itemids=[225152, 229597]),

    'nitroglycerin': dict(group='antihypertensive', itemids=[222056]),
    'nicardipine': dict(group='antihypertensive', itemids=[229624, 222042]),
    'nitroprusside': dict(group='antihypertensive', itemids=[222051]),
    'esmolol': dict(group='antihypertensive', itemids=[221429]),
    'labetalol': dict(group='antihypertensive', itemids=[225153]),
    'diltiazem': dict(group='antihypertensive', itemids=[221468]),
    'epoprostenol': dict(group='antihypertensive', itemids=[229760]),

    'amiodarone': dict(group='antiarrhythmic', itemids=[229654, 221347]),

    'furosemide': dict(group='diuretic', itemids=[228340, 221794]),
    'bumetanide': dict(group='diuretic', itemids=[229639]),
    'mannitol': dict(group='diuretic', itemids=[227531]),
}


DRUG_GROUPS = list(dict.fromkeys(d['group'] for d in DRUGS.values()))


def drugs_in(*groups):
    """Names of the DRUGS that belong to any of `groups`, e.g. drugs_in('vasoactive')."""
    return [n for n, d in DRUGS.items() if d['group'] in groups]


# rateuom conversion tables used by standardize_rate (everything to mcg/kg/min or units/min)
AMOUNT_TO_MCG = {'mcg': 1.0, 'mg': 1e3, 'ng': 1e-3, 'grams': 1e6}
MINUTES_PER = {'min': 1, 'hour': 60}


def standardize_rate(rate, rateuom, weight):
    """Infusion rate in mcg/kg/min (units/min for unit-based drugs). Mass rates not given per kg are divided by `weight`
    (patientweight); per-kg rates only change in amount and time unit. Raises on an rateuom it cannot convert."""
    factor = pd.Series(np.nan, index=rate.index)
    for uom in rateuom.dropna().unique():
        amount, *per, time = uom.split('/') if '/' in uom else (uom, '?')
        if time not in MINUTES_PER or per not in ([], ['kg']) or amount not in (*AMOUNT_TO_MCG, 'units'):
            raise ValueError(f"no conversion for rateuom {uom!r}")
        rows = rateuom == uom
        f = AMOUNT_TO_MCG.get(amount, 1.0) / MINUTES_PER[time]
        factor[rows] = f if amount == 'units' or per else f / weight[rows]
    return rate * factor


# norepinephrine equivalents of the standardized rates (Kotani 2023): vasopressin and angiotensin II are per unit/mcg
NEQ_WEIGHTS = {'norepinephrine': 1.0, 'epinephrine': 1.0, 'dopamine': 0.01, 'phenylephrine': 0.06, 'vasopressin': 2.5, 'angiotensin_ii': 2.5}


def norepinephrine_equivalent(grid):
    """Norepinephrine-equivalent dose per row of `grid` (one standardized rate column per drug, NaN = not
    infused), the sum of the rates weighted by NEQ_WEIGHTS.
    """
    return sum(w * grid[d].fillna(0) for d, w in NEQ_WEIGHTS.items() if d in grid)


# ---- Labs: (category, label) of d_labitems -> column name; each also gets a <name>_abnormal flag ----
LABS = {
    ('Chemistry', 'Sodium'): 'sodium',
    ('Chemistry', 'Potassium'): 'potassium',
    ('Chemistry', 'Creatinine'): 'creatinine',
    ('Chemistry', 'Bicarbonate'): 'bicarbonate',
    ('Chemistry', 'Chloride'): 'chloride',
    ('Chemistry', 'Urea Nitrogen'): 'urea_nitrogen',
    ('Chemistry', 'Anion Gap'): 'anion_gap',
    ('Chemistry', 'Magnesium'): 'magnesium',
    ('Chemistry', 'Glucose'): 'glucose',
    ('Chemistry', 'Phosphate'): 'phosphate',
    ('Chemistry', 'Calcium, Total'): 'calcium_total',
    ('Chemistry', 'Alanine Aminotransferase (ALT)'): 'alt',
    ('Chemistry', 'Asparate Aminotransferase (AST)'): 'ast',
    ('Chemistry', 'Alkaline Phosphatase'): 'alkaline_phosphatase',
    ('Chemistry', 'Bilirubin, Total'): 'bilirubin_total',
    ('Chemistry', 'Albumin'): 'albumin',
    ('Hematology', 'Hematocrit'): 'hematocrit',
    ('Hematology', 'Hemoglobin'): 'hemoglobin',
    ('Hematology', 'Platelet Count'): 'platelets',
    ('Hematology', 'White Blood Cells'): 'white_blood_cells',
    ('Hematology', 'MCH'): 'mch',
    ('Hematology', 'MCHC'): 'mchc',
    ('Hematology', 'MCV'): 'mcv',
    ('Hematology', 'RDW'): 'rdw',
    ('Hematology', 'RDW-SD'): 'rdw_sd',
    ('Hematology', 'Red Blood Cells'): 'red_blood_cells',
    ('Hematology', 'INR(PT)'): 'inr',
    ('Hematology', 'PT'): 'pt',
    ('Hematology', 'PTT'): 'ptt',
    ('Blood Gas', 'pH'): 'ph',
    ('Blood Gas', 'Calculated Total CO2'): 'tco2',
    ('Blood Gas', 'pCO2'): 'pco2',
    ('Blood Gas', 'pO2'): 'po2',
    ('Blood Gas', 'Lactate'): 'lactate',
}
LAB_COLUMNS = [c for alias in LABS.values() for c in (alias, f'{alias}_abnormal')]


# ---- ICD phenotypes: an admission has the phenotype if any of its ICD-10 codes starts with one of the prefixes ----
def codes(letter, first, last):
    """ICD-10 category prefixes from letter+first to letter+last, zero-padded: codes('I', 5, 8) -> ('I05', 'I06', 'I07', 'I08')."""
    return tuple(f'{letter}{i:02d}' for i in range(first, last + 1))


PHENOTYPES = {
    'hypertension': ('I10', 'I11', 'I12', 'I13', 'I15', 'I16'),
    'heart_failure': ('I50', 'I110', 'I130', 'I132'),
    'ischemic_heart_disease': codes('I', 20, 25),
    'acute_coronary_syndrome': ('I200', 'I21', 'I22', 'I24'),
    'arrhythmia': ('I47', 'I48', 'I490'),
    'valvular_disease': codes('I', 5, 8) + codes('I', 34, 39),
    'pulmonary_hypertension': ('I27',),
    'cerebrovascular': codes('I', 60, 69) + ('G45',),
    'peripheral_vascular_disease': ('I70', 'I71', 'I73', 'I74'),
    'hypotension': ('I95',),
    'shock': ('R57', 'R6521'),
    'sepsis': ('A40', 'A41', 'R652'),
    'respiratory_failure': ('J96', 'J80', 'R092'),
    'pneumonia': codes('J', 12, 18) + ('J69',),
    'copd': codes('J', 41, 44),
    'acute_kidney_injury': ('N17',),
    'chronic_kidney_disease': ('N18',),
    'diabetes': codes('E', 8, 13),
    'hyperlipidemia': ('E78',),
    'obesity': ('E66',),
    'hypothyroidism': ('E02', 'E03', 'E890'),
    'fluid_electrolyte_disorder': ('E83', 'E86', 'E87'),
    'anemia': codes('D', 50, 64),
    'coagulopathy_thrombocytopenia': codes('D', 65, 69),
    'liver_disease': codes('K', 70, 77),
    'delirium_encephalopathy': ('F05', 'G92', 'G934', 'R410'),
    'seizure': ('G40', 'R56'),
    'depression_anxiety': ('F32', 'F33', 'F41'),
    'alcohol_use': ('F10',),
    'tobacco_use': ('F17', 'Z720', 'Z87891'),
    'cancer': ('C',),
}


def phenotypes_from_static(static):
    """static.parquet (icd_codes: JSON list of an admission's ICD-10 codes) -> one row per admission (index hadm_id) with a boolean column
    per phenotype. An admission without ICD-10 codes (icd_codes '[]') has no phenotype labels, so it is not in the table."""
    adm = static.drop_duplicates('hadm_id').set_index('hadm_id')['icd_codes'].map(json.loads)
    adm = adm[adm.str.len() > 0]
    return pd.DataFrame({name: adm.map(lambda cs, p=prefixes: any(c.startswith(p) for c in cs)) for name, prefixes in PHENOTYPES.items()})

def group_ethnicity(race):
    """MIMIC-IV admissions.race strings -> WHITE, BLACK, HISPANIC/LATINO, ASIAN, OTHER or UNKNOWN (Series, same index)."""
    race = pd.Series(race)
    groups = [
        (race.eq('WHITE') | race.str.startswith('WHITE - ', na=False) | race.eq('PORTUGUESE'), 'WHITE'),
        (race.str.startswith('BLACK/', na=False), 'BLACK'),
        (race.str.startswith('HISPANIC', na=False) | race.eq('SOUTH AMERICAN'), 'HISPANIC/LATINO'),
        (race.eq('ASIAN') | race.str.startswith('ASIAN - ', na=False), 'ASIAN'),
        (race.isna() | race.isin(['UNKNOWN', 'PATIENT DECLINED TO ANSWER', 'UNABLE TO OBTAIN']), 'UNKNOWN'),
    ]
    return pd.Series(np.select([c for c, _ in groups], [g for _, g in groups], default='OTHER'), index=race.index)