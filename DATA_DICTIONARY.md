# Analysis input data dictionary

The CSV starts with one row per selected participant. Keep the frozen row order
when independently reproducing the original analyses. The bundled file in
`demo_inputs/` contains fictional data throughout. The same column names and
types apply to an authorized input. Empty numeric cells are missing.

## Identifiers, age and validation

| Fields | Meaning |
| --- | --- |
| `record_id`, `person_id_rules` | Stable unique record and participant identifiers. The synthetic file uses `DEMO-xxxx`. |
| `final_validation_group` | The grouping used in inner and outer splits and clustered analyses. Participants with a possible shared identifier receive a common group label and must have the same analysis sex within that group. |
| `analysis_age` | Recorded or independently confirmed chronological age in years. Finite numeric. |
| `analysis_sex` | Analysis code. 1 is men and 2 is women. |
| `age_label_eligible` | Boolean. True for every included record. |
| `age_confirmation_current`, `age_historically_model_suggested` | Boolean provenance indicators. The latter identifies previously model-suggested ages and must be paired with current confirmation in the frozen input. These fields are used in sensitivity summaries. |
| `survey_year` | Integer calendar year or blank. The temporal holdout trains on 2020–2021 and tests on 2022. The grouped split uses this year only for temporal validation. |
| `original_recruitment_window` | Boolean indicator for the prespecified calendar-window sensitivity summary of held-out predictions. |

## DXA measures

Each pattern uses these seven suffixes, in model order.

| Suffix | Site |
| --- | --- |
| `l1`, `l2`, `l3`, `l4` | Lumbar vertebrae L1–L4 |
| `lumbar_total` | Total lumbar spine |
| `femoral_neck` | Femoral neck |
| `total_hip` | Total hip |

- `bmd_<site>_provisional` is recorded areal BMD in g/cm², using the analytical field names inherited from the project. All seven values must be finite, greater than zero and at most 3.
- `t_<site>_recorded` and `z_<site>_recorded` are the recorded unitless DXA scores. Missing values are permitted. The relationship plots require sufficient valid observations in both sexes.
- The demonstration calculates fictional T and Z values using arbitrary formulas that are independent of scanner reference tables.

## Quartile analyses and outcome fields

| Fields | Use |
| --- | --- |
| `height_cm`, `weight_kg`, `bmi_recorded` | Recorded height, weight and BMI in cm, kg and kg/m². Publication-style quartile tables show BMI alongside the other characteristics. |
| `vitamin_d_25oh`, `ctx`, `osteocalcin`, `pinp`, `pth` | Bone-related biochemical measurements in original recorded units. |
| `creatinine`, `alp`, `phosphate`, `magnesium`, `calcium` | Other biochemical measurements in original recorded units. |
| `systolic_bp_recorded`, `diastolic_bp_recorded`, `glucose_recorded` | Exploratory recorded measures. Join these to the frozen input by record identifier before running the package. |
| `<outcome>_censored` | Optional Boolean indicators for values with censoring annotations. Censored values are set to missing for these exact-value analyses. |
| `menopause_status_recorded` | Recorded questionnaire code. Code 1 is provisionally treated as postmenopausal and code 0 as premenopausal. Blanks, NA and other codes are unknown. The postmenopausal fraction uses known codes as its denominator. The unknown fraction uses all women in the quartile. |

Models log-transform CTX, osteocalcin, PINP, PTH, creatinine, ALP, phosphate and
glucose after excluding nonpositive or missing observations. No values are
imputed. Laboratory units remain those supplied by the study and should be
checked before substantive interpretation. Study-specific cohort eligibility
is determined upstream of these scripts.
