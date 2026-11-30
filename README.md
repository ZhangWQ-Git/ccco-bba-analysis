# CCCO BBA analysis

Reproducibility materials for a study of DXA-derived bone biological age (BBA)
and bone biological age acceleration (BBAA) in the Ganzhou CCCO cohort.

This package contains the Python analysis and plotting code plus 400 fictional
rows with the same analytical schema. The demonstration inputs were generated
from fixed equations and seeded random numbers without reading or fitting to
study data. Demonstration outputs should be used to inspect the workflow.
Recomputing the manuscript's numerical results requires authorized cohort data.

## Run the demonstration

Use Python 3.12 and a terminal from the repository root. These commands
run the analysis with the Python and package versions tested on macOS. Windows users
can run the same Python and pip commands using their environment's Python
executable. The analysis runs locally after the dependencies are installed.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_analysis.py
```

Allow a few minutes for nested cross-validation and figure rendering. The
default output is `demo_outputs/`. Choose a new output folder on a subsequent
run, for example `python run_analysis.py --output demo_repeat`. The fixed
example inputs can be regenerated with `python generate_demo.py`.

## Analysis and outputs

| Step | What the program does | Where to inspect |
| --- | --- | --- |
| Predict BBA | Fit separate models by sex with seven BMD measures. Select models and tune them by MAE inside three training folds. Evaluate in five grouped outer folds and a separate temporal holdout. | `tables/prediction_metrics.csv`, `coverage_by_tolerance.csv`, `prediction_intervals.csv` |
| Explain the model | Permute individual sites and anatomically related groups in outer test folds. Report the change in MAE and the range of fold means. | `tables/permutation_importance_ranked.csv`, `permutation_importance.csv`, importance figures |
| Compute BBAA | Subtract the age-expected BBA from each held-out BBA. The age calibration uses only inner out-of-fold predictions from the corresponding outer training data. Form sex-specific quartiles. | `intermediate/main_oof.csv`, `tables/main_quartile_cutpoints.csv` |
| Compare quartiles | Summarize continuous variables as mean (SD), count recorded female menopause categories, and run adjusted continuous and Q2–Q4 versus Q1 comparisons. | `tables/bbaa_quartile_table_*.csv`, `female_menopause_by_quartile.csv`, `bbaa_*_adjusted.csv` |
| Generate figures | Plot model performance, importance, quartile results, and BBA relationships with BMD, T-scores and Z-scores. | `figures/`, `tables/bmd_t_z_bba_relationships.csv` |

T-scores and Z-scores are used for descriptive plots only. The primary
prediction model uses seven BMD inputs. Models selected for coverage within
±8 years are reported as an exploratory comparison. Confidence intervals for aggregate prediction performance and adjusted
associations are conditional on the saved out-of-fold predictions. The association analyses are
cross-sectional.

The scripts generate PNG and PDF figures. They use Times New Roman when
available, with a serif fallback for systems without it. Demonstration figures
carry a synthetic-data label. Generated outputs and fitted models are excluded
from the package and ignored in Git.

## Use with authorized inputs

Follow the study team's data access conditions and the
[data dictionary](DATA_DICTIONARY.md). The entry point starts from the frozen
analysis table, with a single selected record per participant and the
validation groups already established. The code operates downstream of
private screening, data entry, case adjudication and clinical corrections.

```sh
python run_analysis.py \
  --input /path/to/controlled/frozen_analysis.csv \
  --output /path/to/controlled/results_run_1 \
  --cohort-flow /path/to/controlled/aggregate_flow.json
```

Keep the controlled input, generated outputs and fitted models outside the
repository. The optional cohort-flow JSON contains eight aggregate counts and
controls only the flow figure. Its structure is shown in
`demo_inputs/synthetic_cohort_flow.json`. Follow the study team's approved data
access procedure for requests concerning the patient-level dataset.

## Citation

For a paper or review response, cite the version-specific Zenodo record
associated with the release tag used. The authors and software license for
the eventual release should be confirmed by the study team.
