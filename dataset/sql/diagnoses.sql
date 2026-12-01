-- ICD-10 codes of the matched cohort's hospital admissions, in the format of the icd_codes column of static.parquet
-- (full_preprocessing.diagnoses_by_admission): one row per admission.
--
-- Requires the query parameters @subject_ids and @hadm_ids (ARRAY<INT64>), taken from the
-- matched (subject_id, hadm_id) pairs. hadm_id identifies a single subject, so filtering both
-- arrays returns exactly the diagnoses of those pairs.
-- {version} in the table names is filled by run_query from template_params={'version': ...}.
--
-- Columns:
--   hadm_id      every admission of @hadm_ids, once
--   icd_codes    JSON list of the admission's ICD-10 codes (trimmed, in seq_num order), as Python's json.dumps writes it:
--                '["N179", "I5033", "I10"]'; '[]' if the admission has no ICD-10 code.

WITH adm AS (
    SELECT DISTINCT hadm_id
    FROM UNNEST(@hadm_ids) AS hadm_id
)

, dx AS (
    SELECT dx.hadm_id, dx.seq_num, TRIM(dx.icd_code) AS icd_code
    FROM `physionet-data.mimiciv_{version}_hosp.diagnoses_icd` dx
    WHERE dx.subject_id IN UNNEST(@subject_ids)
        AND dx.hadm_id IN UNNEST(@hadm_ids)
        AND dx.icd_version = 10
)

SELECT
    adm.hadm_id
    , '[' || IFNULL(STRING_AGG('"' || dx.icd_code || '"', ', ' ORDER BY dx.seq_num), '') || ']' AS icd_codes
FROM adm
LEFT JOIN dx
    ON dx.hadm_id = adm.hadm_id
GROUP BY adm.hadm_id
ORDER BY adm.hadm_id
