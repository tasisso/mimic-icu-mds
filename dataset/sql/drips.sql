-- Medication infusions of the cohort's ICU stays):
-- per stay, one row per interval between consecutive titration start / end times, so the set of running infusions is
-- constant within a row, with the standardized rate of every drug of ehr_utils.DRUGS and the norepinephrine equivalent.
--
-- Requires the query parameter @stay_ids (ARRAY<INT64>).
-- {version} in the table names is filled by run_query from template_params={'version': ...}.
--
-- Titrations: inputevents rows of ordercategoryname '01-Drips' whose itemid is in drug_map (ehr_utils.DRUGS), with the
-- rate standardized as ehr_utils.standardize_rate does: to mcg/kg/min, or units/min for unit-based drugs (vasopressin,
-- heparin). Mass rates not given per kg are divided by patientweight; per-kg rates and unit rates only change in amount
-- and time unit.
--
-- Columns:
--   stay_id, starttime, endtime    the interval
--   <drug>                         highest standardized rate among the drug's titrations covering the interval, NULL = not
--                                  infusing; in ehr_utils.DRUGS order
--   neq                            norepinephrine equivalent (Kotani 2023, ehr_utils.NEQ_WEIGHTS), mcg/kg/min:
--                                  norepinephrine + epinephrine + 0.01 dopamine + 0.06 phenylephrine
--                                  + 2.5 vasopressin (units/min) + 2.5 angiotensin II (mcg/kg/min)

WITH drug_map AS (
    SELECT itemid, drug FROM UNNEST([
        -- vasoactive
        STRUCT(221653 AS itemid, 'dobutamine' AS drug)
        , STRUCT(221662, 'dopamine')
        , STRUCT(221289, 'epinephrine')
        , STRUCT(221906, 'norepinephrine')
        , STRUCT(221749, 'phenylephrine')
        , STRUCT(229630, 'phenylephrine')                  -- 50 / 250
        , STRUCT(229632, 'phenylephrine')                  -- 200 / 250
        , STRUCT(222315, 'vasopressin')
        , STRUCT(221986, 'milrinone')
        , STRUCT(229764, 'angiotensin_ii')
        , STRUCT(229709, 'angiotensin_ii')
        -- sedative
        , STRUCT(222168, 'propofol')
        , STRUCT(229420, 'dexmedetomidine')
        , STRUCT(225942, 'fentanyl')
        , STRUCT(221668, 'midazolam')
        , STRUCT(221833, 'hydromorphone')
        , STRUCT(225154, 'morphine')
        , STRUCT(221712, 'ketamine')
        -- anticoagulant
        , STRUCT(225152, 'heparin')
        , STRUCT(229597, 'heparin')                        -- Impella purge
        -- antihypertensive
        , STRUCT(222056, 'nitroglycerin')
        , STRUCT(229624, 'nicardipine')                    -- 40 mg / 200 mL
        , STRUCT(222042, 'nicardipine')
        , STRUCT(222051, 'nitroprusside')
        , STRUCT(221429, 'esmolol')
        , STRUCT(225153, 'labetalol')
        , STRUCT(221468, 'diltiazem')
        , STRUCT(229760, 'epoprostenol')
        -- antiarrhythmic
        , STRUCT(229654, 'amiodarone')                     -- 450 / 250
        , STRUCT(221347, 'amiodarone')
        -- diuretic
        , STRUCT(228340, 'furosemide')                     -- 250 / 50
        , STRUCT(221794, 'furosemide')
        , STRUCT(229639, 'bumetanide')
        , STRUCT(227531, 'mannitol')
    ])
)

, drips AS (
    SELECT ie.stay_id, ie.starttime, ie.endtime, m.drug, ie.rate, ie.rateuom, ie.patientweight
    FROM `physionet-data.mimiciv_{version}_icu.inputevents` ie
    INNER JOIN drug_map m
        ON ie.itemid = m.itemid
    WHERE ie.stay_id IN UNNEST(@stay_ids)
        AND ie.ordercategoryname = '01-Drips'
)

-- standardized rate: amount -> mcg (units stay units), hour -> min, / patientweight unless per kg or units
, titrations AS (
    SELECT stay_id, starttime, endtime, drug
        , IF(
            REGEXP_CONTAINS(rateuom, r'^(mcg|mg|ng|grams|units)(/kg)?/(min|hour)$')
            , IEEE_DIVIDE(
                rate
                    * CASE REGEXP_EXTRACT(rateuom, r'^([a-z]+)/')
                        WHEN 'mcg' THEN 1.0 WHEN 'mg' THEN 1.0e3 WHEN 'ng' THEN 1.0e-3 WHEN 'grams' THEN 1.0e6 WHEN 'units' THEN 1.0
                    END
                    / IF(REGEXP_EXTRACT(rateuom, r'/([a-z]+)$') = 'hour', 60.0, 1.0)
                , IF(REGEXP_EXTRACT(rateuom, r'^([a-z]+)/') = 'units' OR REGEXP_CONTAINS(rateuom, r'/kg/'), 1.0, patientweight)
            )
            , NULL
        ) AS rate
    FROM drips
)

, valid AS (
    SELECT * FROM titrations WHERE rate IS NOT NULL
)

-- every start / end time of a titration in the stay, and the next one
, tm AS (
    SELECT stay_id, starttime AS t FROM valid
    UNION DISTINCT
    SELECT stay_id, endtime AS t FROM valid
)

, intervals AS (
    SELECT stay_id, starttime, endtime
    FROM (
        SELECT stay_id, t AS starttime, LEAD(t) OVER (PARTITION BY stay_id ORDER BY t) AS endtime
        FROM tm
    )
    -- the last time of a stay starts no interval
    WHERE endtime IS NOT NULL
)

, rates AS (
    SELECT i.stay_id, i.starttime, i.endtime
        , MAX(IF(v.drug = 'dobutamine', v.rate, NULL)) AS dobutamine
        , MAX(IF(v.drug = 'dopamine', v.rate, NULL)) AS dopamine
        , MAX(IF(v.drug = 'epinephrine', v.rate, NULL)) AS epinephrine
        , MAX(IF(v.drug = 'norepinephrine', v.rate, NULL)) AS norepinephrine
        , MAX(IF(v.drug = 'phenylephrine', v.rate, NULL)) AS phenylephrine
        , MAX(IF(v.drug = 'vasopressin', v.rate, NULL)) AS vasopressin
        , MAX(IF(v.drug = 'milrinone', v.rate, NULL)) AS milrinone
        , MAX(IF(v.drug = 'angiotensin_ii', v.rate, NULL)) AS angiotensin_ii
        , MAX(IF(v.drug = 'propofol', v.rate, NULL)) AS propofol
        , MAX(IF(v.drug = 'dexmedetomidine', v.rate, NULL)) AS dexmedetomidine
        , MAX(IF(v.drug = 'fentanyl', v.rate, NULL)) AS fentanyl
        , MAX(IF(v.drug = 'midazolam', v.rate, NULL)) AS midazolam
        , MAX(IF(v.drug = 'hydromorphone', v.rate, NULL)) AS hydromorphone
        , MAX(IF(v.drug = 'morphine', v.rate, NULL)) AS morphine
        , MAX(IF(v.drug = 'ketamine', v.rate, NULL)) AS ketamine
        , MAX(IF(v.drug = 'heparin', v.rate, NULL)) AS heparin
        , MAX(IF(v.drug = 'nitroglycerin', v.rate, NULL)) AS nitroglycerin
        , MAX(IF(v.drug = 'nicardipine', v.rate, NULL)) AS nicardipine
        , MAX(IF(v.drug = 'nitroprusside', v.rate, NULL)) AS nitroprusside
        , MAX(IF(v.drug = 'esmolol', v.rate, NULL)) AS esmolol
        , MAX(IF(v.drug = 'labetalol', v.rate, NULL)) AS labetalol
        , MAX(IF(v.drug = 'diltiazem', v.rate, NULL)) AS diltiazem
        , MAX(IF(v.drug = 'epoprostenol', v.rate, NULL)) AS epoprostenol
        , MAX(IF(v.drug = 'amiodarone', v.rate, NULL)) AS amiodarone
        , MAX(IF(v.drug = 'furosemide', v.rate, NULL)) AS furosemide
        , MAX(IF(v.drug = 'bumetanide', v.rate, NULL)) AS bumetanide
        , MAX(IF(v.drug = 'mannitol', v.rate, NULL)) AS mannitol
    FROM intervals i
    -- the titrations running over the whole interval
    LEFT JOIN valid v
        ON v.stay_id = i.stay_id
            AND i.starttime >= v.starttime
            AND i.endtime <= v.endtime
    GROUP BY i.stay_id, i.starttime, i.endtime
)

SELECT *
    , COALESCE(norepinephrine, 0)
        + COALESCE(epinephrine, 0)
        + 0.01 * COALESCE(dopamine, 0)
        + 0.06 * COALESCE(phenylephrine, 0)
        + 2.5 * COALESCE(vasopressin, 0)
        + 2.5 * COALESCE(angiotensin_ii, 0) AS neq
FROM rates
ORDER BY stay_id, starttime
