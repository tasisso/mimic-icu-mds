-- Blood lab results of the matched cohort's hospital admissions, in the format of lab_events.parquet
-- (full_preprocessing.write_lab_events): one row per draw (hadm_id, charttime), ordered by hadm_id, charttime.
--
-- Requires the query parameters @subject_ids and @hadm_ids (ARRAY<INT64>), taken from the
-- matched (subject_id, hadm_id) pairs.
-- {version} in the table names is filled by run_query from template_params={'version': ...}.
--
-- Labs: the (category, label) pairs of ehr_utils.LABS, blood laboratory measurements only. 
-- Several results can exist for one lab at one draw. Only a rerun can cause this here: the same item measured on two
-- specimens with the same collection time (29 of 91,707 results in the cohort, 6 to 128 minutes apart in storetime). The
-- later one is kept: lab event IDs are assigned in time order (the later result has the larger ID in every checked pair,
-- and in all 29 cases had the later storetime), unlike specimen IDs, which are not ordered. 
--
-- Columns:
--   hadm_id, draw_id, charttime    the draw; draw_id numbers the draws 0, 1, ... in hadm_id, charttime order
--   per lab, in ehr_utils.LAB_COLUMNS order (the short names are the aliases below):
--   <lab>             numeric value (NULL if the lab was not measured in the draw, or the result is not numeric)
--   <lab>_abnormal    1 if flagged abnormal, 0 if measured and not abnormal, NULL if not measured.
--                     Every lab selected here has a reference range, so an unflagged result is normal.

WITH labs AS (
    SELECT
        le.subject_id, le.hadm_id, le.charttime
        , le.itemid, le.labevent_id, d.label
        , le.valuenum
        , IF(le.flag = 'abnormal', 1, 0) AS abnormal
    FROM `physionet-data.mimiciv_{version}_hosp.labevents` le
    INNER JOIN `physionet-data.mimiciv_{version}_hosp.d_labitems` d
        ON le.itemid = d.itemid
    WHERE le.subject_id IN UNNEST(@subject_ids)
        AND le.hadm_id IN UNNEST(@hadm_ids)
        AND d.fluid = 'Blood'
        AND (d.category, d.label) IN (
        ('Chemistry', 'Sodium')
        , ('Chemistry', 'Potassium')
        , ('Chemistry', 'Creatinine')
        , ('Chemistry', 'Bicarbonate')
        , ('Chemistry', 'Chloride')
        , ('Chemistry', 'Urea Nitrogen')
        , ('Chemistry', 'Anion Gap')
        , ('Chemistry', 'Magnesium')
        , ('Chemistry', 'Glucose')
        , ('Chemistry', 'Phosphate')
        , ('Chemistry', 'Calcium, Total')
        , ('Chemistry', 'Alanine Aminotransferase (ALT)')
        , ('Chemistry', 'Asparate Aminotransferase (AST)')
        , ('Chemistry', 'Alkaline Phosphatase')
        , ('Chemistry', 'Bilirubin, Total')
        , ('Chemistry', 'Albumin')
        , ('Hematology', 'Hematocrit')
        , ('Hematology', 'Hemoglobin')
        , ('Hematology', 'Platelet Count')
        , ('Hematology', 'White Blood Cells')
        , ('Hematology', 'MCH')
        , ('Hematology', 'MCHC')
        , ('Hematology', 'MCV')
        , ('Hematology', 'RDW')
        , ('Hematology', 'RDW-SD')
        , ('Hematology', 'Red Blood Cells')
        , ('Hematology', 'INR(PT)')
        , ('Hematology', 'PT')
        , ('Hematology', 'PTT')
        , ('Blood Gas', 'pH')
        , ('Blood Gas', 'Calculated Total CO2')
        , ('Blood Gas', 'pCO2')
        , ('Blood Gas', 'pO2')
        , ('Blood Gas', 'Lactate')
        )
)

-- one result per lab and draw: the lowest itemid, then the latest result (highest labevent_id)
, one_per_lab AS (
    SELECT *
        , ROW_NUMBER() OVER (
            PARTITION BY hadm_id, charttime, label ORDER BY itemid, labevent_id DESC
        ) AS rn
    FROM labs
)

, draws AS (
    SELECT
        hadm_id, charttime
        , MAX(IF(label = 'Sodium', valuenum, NULL)) AS sodium
        , MAX(IF(label = 'Sodium', abnormal, NULL)) AS sodium_abnormal
        , MAX(IF(label = 'Potassium', valuenum, NULL)) AS potassium
        , MAX(IF(label = 'Potassium', abnormal, NULL)) AS potassium_abnormal
        , MAX(IF(label = 'Creatinine', valuenum, NULL)) AS creatinine
        , MAX(IF(label = 'Creatinine', abnormal, NULL)) AS creatinine_abnormal
        , MAX(IF(label = 'Bicarbonate', valuenum, NULL)) AS bicarbonate
        , MAX(IF(label = 'Bicarbonate', abnormal, NULL)) AS bicarbonate_abnormal
        , MAX(IF(label = 'Chloride', valuenum, NULL)) AS chloride
        , MAX(IF(label = 'Chloride', abnormal, NULL)) AS chloride_abnormal
        , MAX(IF(label = 'Urea Nitrogen', valuenum, NULL)) AS urea_nitrogen
        , MAX(IF(label = 'Urea Nitrogen', abnormal, NULL)) AS urea_nitrogen_abnormal
        , MAX(IF(label = 'Anion Gap', valuenum, NULL)) AS anion_gap
        , MAX(IF(label = 'Anion Gap', abnormal, NULL)) AS anion_gap_abnormal
        , MAX(IF(label = 'Magnesium', valuenum, NULL)) AS magnesium
        , MAX(IF(label = 'Magnesium', abnormal, NULL)) AS magnesium_abnormal
        , MAX(IF(label = 'Glucose', valuenum, NULL)) AS glucose
        , MAX(IF(label = 'Glucose', abnormal, NULL)) AS glucose_abnormal
        , MAX(IF(label = 'Phosphate', valuenum, NULL)) AS phosphate
        , MAX(IF(label = 'Phosphate', abnormal, NULL)) AS phosphate_abnormal
        , MAX(IF(label = 'Calcium, Total', valuenum, NULL)) AS calcium_total
        , MAX(IF(label = 'Calcium, Total', abnormal, NULL)) AS calcium_total_abnormal
        , MAX(IF(label = 'Alanine Aminotransferase (ALT)', valuenum, NULL)) AS alt
        , MAX(IF(label = 'Alanine Aminotransferase (ALT)', abnormal, NULL)) AS alt_abnormal
        , MAX(IF(label = 'Asparate Aminotransferase (AST)', valuenum, NULL)) AS ast
        , MAX(IF(label = 'Asparate Aminotransferase (AST)', abnormal, NULL)) AS ast_abnormal
        , MAX(IF(label = 'Alkaline Phosphatase', valuenum, NULL)) AS alkaline_phosphatase
        , MAX(IF(label = 'Alkaline Phosphatase', abnormal, NULL)) AS alkaline_phosphatase_abnormal
        , MAX(IF(label = 'Bilirubin, Total', valuenum, NULL)) AS bilirubin_total
        , MAX(IF(label = 'Bilirubin, Total', abnormal, NULL)) AS bilirubin_total_abnormal
        , MAX(IF(label = 'Albumin', valuenum, NULL)) AS albumin
        , MAX(IF(label = 'Albumin', abnormal, NULL)) AS albumin_abnormal
        , MAX(IF(label = 'Hematocrit', valuenum, NULL)) AS hematocrit
        , MAX(IF(label = 'Hematocrit', abnormal, NULL)) AS hematocrit_abnormal
        , MAX(IF(label = 'Hemoglobin', valuenum, NULL)) AS hemoglobin
        , MAX(IF(label = 'Hemoglobin', abnormal, NULL)) AS hemoglobin_abnormal
        , MAX(IF(label = 'Platelet Count', valuenum, NULL)) AS platelets
        , MAX(IF(label = 'Platelet Count', abnormal, NULL)) AS platelets_abnormal
        , MAX(IF(label = 'White Blood Cells', valuenum, NULL)) AS white_blood_cells
        , MAX(IF(label = 'White Blood Cells', abnormal, NULL)) AS white_blood_cells_abnormal
        , MAX(IF(label = 'MCH', valuenum, NULL)) AS mch
        , MAX(IF(label = 'MCH', abnormal, NULL)) AS mch_abnormal
        , MAX(IF(label = 'MCHC', valuenum, NULL)) AS mchc
        , MAX(IF(label = 'MCHC', abnormal, NULL)) AS mchc_abnormal
        , MAX(IF(label = 'MCV', valuenum, NULL)) AS mcv
        , MAX(IF(label = 'MCV', abnormal, NULL)) AS mcv_abnormal
        , MAX(IF(label = 'RDW', valuenum, NULL)) AS rdw
        , MAX(IF(label = 'RDW', abnormal, NULL)) AS rdw_abnormal
        , MAX(IF(label = 'RDW-SD', valuenum, NULL)) AS rdw_sd
        , MAX(IF(label = 'RDW-SD', abnormal, NULL)) AS rdw_sd_abnormal
        , MAX(IF(label = 'Red Blood Cells', valuenum, NULL)) AS red_blood_cells
        , MAX(IF(label = 'Red Blood Cells', abnormal, NULL)) AS red_blood_cells_abnormal
        , MAX(IF(label = 'INR(PT)', valuenum, NULL)) AS inr
        , MAX(IF(label = 'INR(PT)', abnormal, NULL)) AS inr_abnormal
        , MAX(IF(label = 'PT', valuenum, NULL)) AS pt
        , MAX(IF(label = 'PT', abnormal, NULL)) AS pt_abnormal
        , MAX(IF(label = 'PTT', valuenum, NULL)) AS ptt
        , MAX(IF(label = 'PTT', abnormal, NULL)) AS ptt_abnormal
        , MAX(IF(label = 'pH', valuenum, NULL)) AS ph
        , MAX(IF(label = 'pH', abnormal, NULL)) AS ph_abnormal
        , MAX(IF(label = 'Calculated Total CO2', valuenum, NULL)) AS tco2
        , MAX(IF(label = 'Calculated Total CO2', abnormal, NULL)) AS tco2_abnormal
        , MAX(IF(label = 'pCO2', valuenum, NULL)) AS pco2
        , MAX(IF(label = 'pCO2', abnormal, NULL)) AS pco2_abnormal
        , MAX(IF(label = 'pO2', valuenum, NULL)) AS po2
        , MAX(IF(label = 'pO2', abnormal, NULL)) AS po2_abnormal
        , MAX(IF(label = 'Lactate', valuenum, NULL)) AS lactate
        , MAX(IF(label = 'Lactate', abnormal, NULL)) AS lactate_abnormal
    FROM one_per_lab
    WHERE rn = 1
    GROUP BY hadm_id, charttime
)

SELECT
    hadm_id
    , ROW_NUMBER() OVER (ORDER BY hadm_id, charttime) - 1 AS draw_id
    , * EXCEPT (hadm_id)
FROM draws
ORDER BY hadm_id, charttime
