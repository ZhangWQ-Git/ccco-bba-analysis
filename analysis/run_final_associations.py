"""Recompute patient-level BBAA descriptions and adjusted associations.

Each selected patient contributes one record. Continuous and quartile models
reuse the previously inspected outcome transformations and covariate design.
Validation-group clustered intervals are conditional on the saved out-of-fold
BBAA. They do not include uncertainty from training a new age model. Missing
outcomes are not imputed. HC3 fits are retained as a sensitivity comparison.
"""

import hashlib
import json

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


import association_methods as previous
from analysis_paths import INPUT, TABLES, TECH


ENDPOINTS = previous.ENDPOINTS + previous.EXPLORATORY
QUARTILES = ["Q1", "Q2", "Q3", "Q4"]


def save(frame, name):
    frame.to_csv(TABLES / name, index=False, encoding="utf-8-sig")


def adjust_q_values(frame, p_column, q_column, groups):
    frame[q_column] = np.nan
    for indices in frame.groupby(groups[0] if len(groups) == 1 else groups).groups.values():
        available = frame.loc[indices, p_column].dropna()
        frame.loc[available.index, q_column] = multipletests(available, method="fdr_bh")[1]


def load_people():
    baseline = pd.read_csv(INPUT, low_memory=False)
    oof = pd.read_csv(TECH / "main_oof.csv", low_memory=False)
    assert baseline.record_id.is_unique and baseline.person_id_rules.is_unique
    assert baseline.age_label_eligible.eq(True).all()
    people = previous.attach_predictions(baseline, oof).copy()
    for variable, *_ in ENDPOINTS:
        censored = f"{variable}_censored"
        if censored in people:
            people.loc[people[censored].fillna(False), variable] = np.nan
    return people


def descriptions(people):
    baseline_rows, quartile_rows, test_rows, profiles = [], [], [], []
    endpoint_family = {row[0]: "exploratory" if row[4] == "Exploratory" else "primary"
                       for row in ENDPOINTS}
    for sex, group in [("All", people), *list(people.groupby("sex"))]:
        for variable, english, chinese, unit in previous.DESCRIPTIVE:
            if variable == "age":
                chinese = "分析年龄"
            values = pd.to_numeric(group[variable], errors="coerce").dropna()
            baseline_rows.append({"sex": sex, "variable": variable, "label": english,
                "label_zh": chinese, "unit": unit, "patients": len(group),
                "n": len(values), "missing_n": len(group) - len(values),
                "mean": values.mean(), "sd": values.std(ddof=1), "median": values.median(),
                "p25": values.quantile(.25), "p75": values.quantile(.75)})
            if sex == "All":
                continue
            samples = []
            for quartile in QUARTILES:
                selected = group.loc[group.bbaa_quartile.eq(quartile)]
                value = pd.to_numeric(selected[variable], errors="coerce").dropna()
                samples.append(value.to_numpy())
                quartile_rows.append({"sex": sex, "variable": variable, "label": english,
                    "label_zh": chinese, "unit": unit, "quartile": quartile,
                    "patients": len(selected), "n": len(value), "missing_n": len(selected) - len(value),
                    "mean": value.mean(), "sd": value.std(ddof=1), "median": value.median(),
                    "p25": value.quantile(.25), "p75": value.quantile(.75)})
            combined = np.concatenate(samples)
            p_value = np.nan
            if all(len(sample) for sample in samples):
                p_value = 1.0 if np.unique(combined).size == 1 else float(stats.kruskal(*samples).pvalue)
            test_rows.append({"sex": sex, "variable": variable, "label": english,
                "label_zh": chinese, "test": "Kruskal-Wallis descriptive comparison",
                "p_value": p_value, "family": endpoint_family.get(variable, "construction_descriptive"),
                "interpretation": "unadjusted descriptive comparison; construction variables are mathematically related"})

        if sex != "All":
            for endpoint in ENDPOINTS:
                variable, english, chinese, unit, category, log_scale = endpoint
                value = pd.to_numeric(group[variable], errors="coerce")
                selected, _, _ = previous.model_data(group, endpoint, "primary")
                censored_name = f"{variable}_censored"
                profiles.append({"sex": sex, "variable": variable, "label": english,
                    "label_zh": chinese, "unit": unit, "category": category,
                    "patients": len(group), "available_numeric": int(value.notna().sum()),
                    "missing_or_censored": int(value.isna().sum()),
                    "censored_n": int(group[censored_name].sum()) if censored_name in group else 0,
                    "nonpositive_n": int(value.le(0).sum()), "adjusted_model_n": len(selected),
                    "min": value.min(), "max": value.max(),
                    "analysis_scale": "natural_log" if log_scale else "original_recorded_scale"})

    baseline = pd.DataFrame(baseline_rows)
    quartiles = pd.DataFrame(quartile_rows)
    tests = pd.DataFrame(test_rows)
    tests["fdr_q"] = np.nan
    analysis_tests = tests.loc[tests.family.ne("construction_descriptive")].copy()
    adjust_q_values(analysis_tests, "p_value", "fdr_q", ["sex", "family"])
    tests.loc[analysis_tests.index, "fdr_q"] = analysis_tests.fdr_q
    save(baseline, "baseline_characteristics.csv")
    save(quartiles, "bbaa_quartile_descriptive.csv")
    save(tests, "bbaa_quartile_descriptive_tests.csv")
    save(pd.DataFrame(profiles), "association_variable_profile.csv")
    for sex in ["Men", "Women"]:
        selected = quartiles.loc[quartiles.sex.eq(sex)].copy()
        selected["display"] = selected.apply(lambda row:
            f"{row['mean']:.2f} ({row['sd']:.2f}); n={row['n']}" if row["n"] >= 2 else (f"{row['mean']:.2f} (—); n=1" if row["n"] == 1 else "—; n=0"), axis=1)
        wide = selected.pivot(index=["variable", "label", "label_zh", "unit"],
                              columns="quartile", values="display").reset_index()
        wide = wide.merge(tests.loc[tests.sex.eq(sex), ["variable", "family", "p_value", "fdr_q"]],
                          on="variable", validate="one_to_one")
        order = {row[0]: index for index, row in enumerate(previous.DESCRIPTIVE)}
        wide["display_order"] = wide.variable.map(order)
        save(wide.sort_values("display_order").drop(columns="display_order"), f"bbaa_quartile_table_{sex}.csv")


def clustered_intervals(rows, group, endpoint, quartiles=False):
    """Retain the reviewed estimates and use the declared dependence groups."""
    selected, y, design = previous.model_data(group, endpoint, "primary")
    terms = ["Q2", "Q3", "Q4"] if quartiles else ["BBAA_per_SD"]
    for term in terms:
        design[term] = selected.bbaa_quartile.eq(term).astype(float) if quartiles else selected.bbaa / group.bbaa.std(ddof=1)
    fitted = sm.OLS(y, design).fit(cov_type="cluster", cov_kwds={
        "groups": selected.final_validation_group, "use_correction": True}, use_t=True)
    global_p = np.nan
    if quartiles:
        contrast = np.zeros((3, len(design.columns)))
        for position, term in enumerate(terms):
            contrast[position, design.columns.get_loc(term)] = 1
        global_p = float(fitted.wald_test(contrast, use_f=True, scalar=True).pvalue)
    for row, term in zip(rows, terms):
        np.testing.assert_allclose(row["beta"], fitted.params[term], rtol=0, atol=1e-10)
        low, high = fitted.conf_int().loc[term]
        effects = np.expm1([low, high]) * 100 if endpoint[5] else np.array([low, high])
        row.update({"ci_low": low, "ci_high": high,
            "effect_low": effects[0], "effect_high": effects[1],
            "standardized_ci_low": low / np.std(y, ddof=1),
            "standardized_ci_high": high / np.std(y, ddof=1),
            "p_value": fitted.pvalues[term], "validation_groups": selected.final_validation_group.nunique(),
            "interval_method": "validation-group CR1 t intervals conditional on fixed saved OOF BBAA"})
        if quartiles:
            row["global_p"] = global_p
    return rows


def run():
    TABLES.mkdir(exist_ok=True)
    people = load_people()
    descriptions(people)
    continuous, quartile_rows, hc3_sensitivity = [], [], []
    for sex, group in people.groupby("sex"):
        for endpoint in ENDPOINTS:
            hc3 = previous.fit_continuous(group, endpoint)
            hc3_sensitivity.append(hc3.copy())
            continuous.extend(clustered_intervals([hc3], group, endpoint))
            quartile_rows.extend(clustered_intervals(previous.fit_quartiles(group, endpoint), group, endpoint, quartiles=True))
    continuous = pd.DataFrame(continuous)
    quartiles = pd.DataFrame(quartile_rows)
    omnibus = quartiles[["sex", "outcome", "label", "label_zh", "family", "global_p"]].drop_duplicates().reset_index(drop=True)
    adjust_q_values(continuous, "p_value", "fdr_q", ["sex", "family"])
    adjust_q_values(continuous, "p_value", "fdr_q_both_sexes", ["family"])
    adjust_q_values(quartiles, "p_value", "contrast_fdr_q", ["sex", "family"])
    adjust_q_values(omnibus, "global_p", "global_fdr_q", ["sex", "family"])
    quartiles = quartiles.merge(omnibus[["sex", "outcome", "global_fdr_q"]],
                                on=["sex", "outcome"], validate="many_to_one")
    save(continuous, "bbaa_continuous_adjusted.csv")
    save(quartiles, "bbaa_quartile_adjusted.csv")
    save(omnibus, "bbaa_quartile_omnibus.csv")
    hc3 = pd.DataFrame(hc3_sensitivity)
    adjust_q_values(hc3, "p_value", "fdr_q", ["sex", "family"])
    save(hc3, "bbaa_hc3_sensitivity.csv")
    people.to_csv(TECH / "association_people.csv", index=False, encoding="utf-8-sig")
    summary = {"patients": len(people), "primary_outcomes_per_sex": 13,
        "exploratory_outcomes_per_sex": 3, "continuous_models": len(continuous),
        "quartile_contrasts": len(quartiles), "quartile_omnibus_tests": len(omnibus),
        "primary_significant_q05": continuous.loc[continuous.family.eq("primary")].groupby("sex").fdr_q.apply(lambda values: int(values.lt(.05).sum())).to_dict(),
        "source_sha256": {"analysis_input": hashlib.sha256(INPUT.read_bytes()).hexdigest(),
                          "main_oof.csv": hashlib.sha256((TECH / "main_oof.csv").read_bytes()).hexdigest()},
        "covariates": "age, age squared, survey year including unknown; additionally BMI for non-anthropometric outcomes",
        "missingness": "complete-case per outcome; censored values remain missing in exact-value analyses",
        "log_scale": [row[0] for row in ENDPOINTS if row[5]],
        "multiplicity": "BH within sex and outcome family; quartile 39 primary contrasts and 13 primary omnibus tests adjusted separately",
        "interval_scope": "validation-group CR1 t intervals conditional on fixed saved OOF BBAA; HC3 sensitivity provided",
        "laboratory_units": "original recorded units, not independently verified",
        "interpretation": "cross-sectional association; external biological-age or fracture-outcome validation unavailable"}
    (TECH / "association_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    run()
