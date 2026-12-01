-- Requires the query parameter @subject_ids (ARRAY<INT64>), taken from the waveform record metadata.
-- Returns all ICU stays of those subjects.
-- {version} in the table names is filled by run_query from template_params={'version': ...}.
--
-- Columns:
--   subject_id, hadm_id, stay_id
--   icu_intime, icu_outtime   the ICU stay (icustays.intime / outtime)
--   icustay_seq               order of the stay within its admission (dense rank of intime)
--   first_icu_stay            icustay_seq = 1
--   hospstay_seq              order of the admission among the subject's admissions with an ICU stay (dense rank of admittime)
--   first_hosp_stay           hospstay_seq = 1
--   age_grouped               age at admission (anchor_age + admission year - anchor_year): <46, 46-55, 56-65, 66-75, 76+
--   ethnicity_grouped         admissions.race grouped as ehr_utils.group_ethnicity: WHITE, BLACK, HISPANIC/LATINO, ASIAN,
--                             OTHER, UNKNOWN
--   gender

WITH t AS (
    SELECT ie.subject_id, ie.hadm_id, ie.stay_id
        , ie.intime AS icu_intime, ie.outtime AS icu_outtime

        -- icu level factors: first ICU stay *for the current hospitalization*
        , DENSE_RANK() OVER (PARTITION BY ie.hadm_id ORDER BY ie.intime) AS icustay_seq

        -- hospital level factors, ranked among the admissions that have an ICU stay
        , DENSE_RANK() OVER (PARTITION BY ie.subject_id ORDER BY adm.admittime) AS hospstay_seq
        , pat.anchor_age + (EXTRACT(YEAR FROM adm.admittime) - pat.anchor_year) AS admission_age
        , adm.race

        -- patient level factors
        , pat.gender
    FROM `physionet-data.mimiciv_{version}_icu.icustays` ie
    INNER JOIN `physionet-data.mimiciv_{version}_hosp.admissions` adm
        ON ie.hadm_id = adm.hadm_id
    INNER JOIN `physionet-data.mimiciv_{version}_hosp.patients` pat
        ON ie.subject_id = pat.subject_id
    WHERE ie.subject_id IN UNNEST(@subject_ids)
)

SELECT
    t.subject_id
    , t.hadm_id
    , t.stay_id
    , t.icu_intime
    , t.icu_outtime
    , t.icustay_seq
    , t.icustay_seq = 1 AS first_icu_stay
    , t.hospstay_seq
    , t.hospstay_seq = 1 AS first_hosp_stay
    -- right-inclusive bins, as pd.cut(bins=[-inf, 45, 55, 65, 75, inf])
    , CASE
        WHEN t.admission_age <= 45 THEN '<46'
        WHEN t.admission_age <= 55 THEN '46-55'
        WHEN t.admission_age <= 65 THEN '56-65'
        WHEN t.admission_age <= 75 THEN '66-75'
        WHEN t.admission_age > 75 THEN '76+'
        ELSE 'nan' END AS age_grouped
    , CASE
        WHEN t.race = 'WHITE' OR t.race LIKE 'WHITE - %'
            OR t.race = 'PORTUGUESE' THEN 'WHITE'
        WHEN t.race LIKE 'BLACK/%' THEN 'BLACK'
        WHEN t.race LIKE 'HISPANIC%'
            OR t.race = 'SOUTH AMERICAN' THEN 'HISPANIC/LATINO'
        WHEN t.race = 'ASIAN' OR t.race LIKE 'ASIAN - %' THEN 'ASIAN'
        WHEN t.race IS NULL
            OR t.race IN ('UNKNOWN', 'PATIENT DECLINED TO ANSWER', 'UNABLE TO OBTAIN')
            THEN 'UNKNOWN'
        ELSE 'OTHER' END AS ethnicity_grouped
    , t.gender
FROM t
ORDER BY t.subject_id, t.hadm_id, t.stay_id
