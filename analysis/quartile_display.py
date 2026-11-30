"""Format the BBAA quartile tables and calculate female menopause counts."""

import pandas as pd

from analysis_paths import TABLES, TECH


QUARTILES = ["Q1", "Q2", "Q3", "Q4"]


def display_count(count, denominator):
    return f"{count}/{denominator} ({count / denominator:.1%})" if denominator else "0/0"


def main():
    people = pd.read_csv(TECH / "association_people.csv", dtype=str, keep_default_na=False,
                         usecols=["sex", "bbaa_quartile", "menopause_status_recorded"])
    women = people.loc[people.sex.eq("Women")].copy()
    codes = women.menopause_status_recorded.str.strip()
    women = women.assign(post=codes.isin(["1", "1.0"]), pre=codes.isin(["0", "0.0"]),
                         blank=codes.str.upper().isin(["", "NA", "N/A"]))
    counts = women.groupby("bbaa_quartile").agg(
        women_n=("sex", "size"), postmenopausal_n=("post", "sum"),
        premenopausal_n=("pre", "sum"), blank_n=("blank", "sum")).loc[QUARTILES]
    counts["known_n"] = counts.postmenopausal_n + counts.premenopausal_n
    counts["unknown_n"] = counts.women_n - counts.known_n
    counts["other_n"] = counts.unknown_n - counts.blank_n
    counts["postmenopausal_fraction_known"] = counts.postmenopausal_n / counts.known_n
    counts["unknown_fraction_all"] = counts.unknown_n / counts.women_n
    counts.to_csv(TABLES / "female_menopause_by_quartile.csv", encoding="utf-8-sig")

    fields = (
        ("menopause_status_recorded", "Postmenopausal (recorded code 1)", "已绝经（编码1）",
         "人数/有效人数 (%)", "postmenopausal_n", "known_n"),
        ("menopause_status_unknown", "Unknown menopause status", "绝经状态未知",
         "人数/本组人数 (%)", "unknown_n", "women_n"),
    )
    for sex in ["Men", "Women"]:
        path = TABLES / f"bbaa_quartile_table_{sex}.csv"
        table = pd.read_csv(path, dtype=str).fillna("")
        table = table.loc[~table.variable.isin(["height_cm", "weight_kg"])].reset_index(drop=True)
        table.loc[pd.to_numeric(table.p_value, errors="coerce").eq(0), "p_value"] = "<1e-300"
        if sex == "Women":
            rows = []
            for variable, english, chinese, unit, numerator, denominator in fields:
                rows.append(dict(variable=variable, label=english, label_zh=chinese, unit=unit,
                                 family="questionnaire_descriptive",
                                 **{q: display_count(counts.loc[q, numerator],
                                                     counts.loc[q, denominator]) for q in QUARTILES}))
            index = table.index[table.variable.eq("bmi_recorded")].item() + 1
            table = pd.concat([table.iloc[:index], pd.DataFrame(rows), table.iloc[index:]])
        table.to_csv(path, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
