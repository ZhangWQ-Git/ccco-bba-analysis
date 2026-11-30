"""Generate fictional input from fixed equations and seeded random numbers."""

from pathlib import Path
import json

import numpy as np
import pandas as pd


DIRECTORY = Path(__file__).resolve().parent / "demo_inputs"
SITES = ("l1", "l2", "l3", "l4", "lumbar_total", "femoral_neck", "total_hip")


def main():
    rng = np.random.default_rng(491820)
    n = 400
    ids = [f"DEMO-{i:04d}" for i in range(1, n + 1)]
    sex = np.repeat([1, 2], n // 2)
    age = rng.integers(38, 89, size=n)
    year_distribution = np.repeat([2020.0, 2021.0, 2022.0, np.nan], [32, 90, 66, 12])
    year = np.concatenate([rng.permutation(year_distribution) for _ in (1, 2)])
    age_score = (age - 60) / 10
    bone_offset = rng.normal(0, .10, n)
    height = rng.normal(167 - 10 * (sex == 2), 6, n)
    bmi = rng.normal(24, 3, n).clip(15, 36)
    historically_suggested = rng.random(n) < .12
    data = pd.DataFrame({
        "record_id": ids, "person_id_rules": ids, "final_validation_group": ids,
        "analysis_age": age, "analysis_sex": sex, "age_label_eligible": True,
        "age_confirmation_current": historically_suggested | (rng.random(n) < .14),
        "age_historically_model_suggested": historically_suggested,
        "survey_year": year, "original_recruitment_window": (year >= 2021) & (rng.random(n) > .1),
        "menopause_status_recorded": np.where(
            (sex == 2) & (rng.random(n) > .16),
            (age + rng.normal(0, 5, n) >= 52).astype(float), np.nan),
    })
    for left, right in [(3, 7), (203, 207)]:
        data.loc[right, "final_validation_group"] = ids[left]
    for i, site in enumerate(SITES):
        bmd = (1.03 + .02 * i - .024 * (sex == 2)
               - (.019 + .004 * (i % 3)) * age_score
               + bone_offset + rng.normal(0, .045, n))
        data[f"bmd_{site}_provisional"] = np.round(bmd, 4)
        data[f"t_{site}_recorded"] = np.round((bmd - 1.12) / .13 + rng.normal(0, .15, n), 2)
        data[f"z_{site}_recorded"] = np.round((bmd - 1.05 + .022 * age_score) / .13
                                              + rng.normal(0, .15, n), 2)
    outcomes = {
        "height_cm": height, "weight_kg": bmi * (height / 100) ** 2, "bmi_recorded": bmi,
        "vitamin_d_25oh": rng.normal(28, 6, n),
        "ctx": rng.lognormal(-1.55, .4, n), "osteocalcin": rng.lognormal(2.55, .33, n),
        "pinp": rng.lognormal(3.78, .35, n), "pth": rng.lognormal(.91, .4, n),
        "creatinine": rng.lognormal(4.40, .20, n), "alp": rng.lognormal(4.33, .24, n),
        "phosphate": rng.lognormal(.08, .18, n), "magnesium": rng.normal(.9, .10, n),
        "calcium": rng.normal(2.30, .13, n), "systolic_bp_recorded": rng.normal(129, 15, n),
        "diastolic_bp_recorded": rng.normal(78, 12, n), "glucose_recorded": rng.lognormal(1.70, .17, n),
    }
    exploratory = {"systolic_bp_recorded", "diastolic_bp_recorded", "glucose_recorded"}
    for field, values in outcomes.items():
        data[field] = np.where(rng.random(n) < .05, np.nan, values.round(4))
        if field not in exploratory:
            data[f"{field}_censored"] = data[field].notna() & (rng.random(n) < .02)
    DIRECTORY.mkdir(exist_ok=True)
    data.to_csv(DIRECTORY / "synthetic_analysis.csv", index=False)
    flow = {"source_records": 430, "source_person_groups": 419, "quality_eligible": 419,
            "medication_positive_excluded": 13, "malignancy_additional_excluded": 6,
            "included_patients": n, "men": n // 2, "women": n // 2}
    (DIRECTORY / "synthetic_cohort_flow.json").write_text(
        json.dumps(flow, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
