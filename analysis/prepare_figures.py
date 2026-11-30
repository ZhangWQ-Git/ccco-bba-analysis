"""Generate the manuscript figure layouts from the analysis outputs."""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score
import statsmodels.api as sm


from analysis_paths import FIGURES, INPUT, SYNTHETIC, TABLES, TECH, cohort_flow
SITES = ["l1", "l2", "l3", "l4", "lumbar_total", "femoral_neck", "total_hip"]
SITE_EN = ["L1", "L2", "L3", "L4", "Total lumbar", "Femoral neck", "Total hip"]
COLORS = {"All": "#476C58", "Men": "#315C78", "Women": "#B45D69"}
FEATURE_LABELS = dict(zip([f"bmd_{site}_provisional" for site in SITES], SITE_EN))
GROUP_LABELS = {"lumbar_group": "Five lumbar measures jointly", "hip_group": "Two hip measures jointly"}
CATALOGUE = []


def configure_fonts():
    system_fonts = Path("/System/Library/Fonts/Supplemental")
    for font in sorted(system_fonts.glob("Times New Roman*.ttf")):
        font_manager.fontManager.addfont(font)
    installed_names = {font.name for font in font_manager.fontManager.ttflist}
    font_family = next(name for name in ("Times New Roman", "Liberation Serif", "DejaVu Serif")
                       if name in installed_names)
    plt.rcParams.update({"font.family": font_family,
        "font.size": 14, "axes.labelsize": 14, "axes.titlesize": 16,
        "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13,
        "figure.titlesize": 16,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def export(figure, key, caption_zh, caption_en, source_tables):
    if not figure.get_constrained_layout():
        figure.tight_layout(pad=1.1)
    if SYNTHETIC:
        figure.text(.5, 0, "SYNTHETIC DEMONSTRATION", ha="center", va="top",
                    fontsize=10, fontweight="bold", color="#6F273D")
    png = FIGURES / f"{key}_en.png"
    pdf = FIGURES / f"{key}_en.pdf"
    figure.savefig(png, dpi=300, facecolor="white", bbox_inches="tight")
    figure.savefig(pdf, facecolor="white", bbox_inches="tight")
    plt.close(figure)
    CATALOGUE.append({"key": key, "language": "en", "png": png.name, "pdf": pdf.name,
                      "caption": caption_en, "caption_zh": caption_zh, "source_tables": source_tables})


def scope_metrics(people, main):
    rows = []
    merged = people[["record_id", "analysis_age", "original_recruitment_window"]].merge(
        main, on="record_id", validate="one_to_one")
    scopes = {"AllFinalPatients": np.ones(len(merged), dtype=bool),
              "AgeOver40": merged.analysis_age.gt(40),
              "WithinOriginalRecruitmentWindow": merged.original_recruitment_window.eq(True)}
    for scope, mask in scopes.items():
        selected = merged.loc[mask]
        for sex, group in [("All", selected), *list(selected.groupby("sex"))]:
            for model in ["MAESelected", "Coverage8Selected"]:
                error = group[f"prediction_{model}"] - group.age
                absolute = error.abs()
                rows.append({"scope": scope, "scheme": "Main", "sex": sex, "model": model,
                    "n": len(group), "mae": absolute.mean(), "rmse": np.sqrt(np.mean(error ** 2)),
                    "r2": r2_score(group.age, group[f"prediction_{model}"]),
                    "within5": absolute.le(5).mean(), "within8": absolute.le(8).mean(),
                    "within12": absolute.le(12).mean(),
                    "interpretation": "supplementary evaluation of fixed full-cohort OOF predictions, without retraining or reselection"})
    pd.DataFrame(rows).to_csv(TABLES / "prediction_scope_sensitivity.csv", index=False, encoding="utf-8-sig")


def flowchart(protocol):
    figure, axis = plt.subplots(figsize=(9, 7))
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.axis("off")
    boxes = [
        (f"Source survey records  {protocol['source_records']:,}\nPatient groups  {protocol['source_person_groups']:,}", .88),
        (f"Candidates after age confirmation  {protocol['quality_eligible']:,}", .63),
        (f"After medication-record screening  {protocol['quality_eligible']-protocol['medication_positive_excluded']:,}", .38),
        (f"Final patients  {protocol['included_patients']:,}\nMen {protocol['men']:,}   Women {protocol['women']:,}", .12)]
    for text, y in boxes:
        axis.add_patch(FancyBboxPatch((.12, y-.065), .76, .13, boxstyle="round,pad=0.012",
                                      facecolor="#F2F5F6", edgecolor="#315C78", linewidth=1.2))
        axis.text(.5, y, text, ha="center", va="center", fontsize=15)
    notes = [
        "No age exclusions at this stage",
        f"Recorded medication positives excluded  {protocol['medication_positive_excluded']}",
        f"Additional explicit malignancy exclusions  {protocol['malignancy_additional_excluded']}"]
    for (_, upper), (_, lower), note in zip(boxes[:-1], boxes[1:], notes):
        axis.annotate("", xy=(.5, lower+.08), xytext=(.5, upper-.08), arrowprops={"arrowstyle": "->", "color": "#315C78"})
        axis.text(.53, (upper+lower)/2, note, va="center", fontsize=12)
    export(figure, "01_最终纳入流程",
        "由原始调查记录重建患者级队列，每人保留一条合格记录。缺失的临床资料仍为未知，纳排依据记录阳性与可核查质量问题。",
        "Patient-level reconstruction with one eligible record per patient. Missing clinical information remains unknown. Exclusions use recorded positives and verifiable quality issues.",
        ["cohort flow input"])


def main_figures(people, main, temporal, metrics, coverage, importance, continuous, quartiles, protocol):
    if protocol is not None:
        flowchart(protocol)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    limits = [min(15, np.floor(main[["age", "bba"]].min().min()/5)*5), max(100, np.ceil(main[["age", "bba"]].max().max()/5)*5)]
    for axis, sex in zip(axes, ["Men", "Women"]):
        selected = main.loc[main.sex.eq(sex)]
        axis.scatter(selected.age, selected.bba, s=7, alpha=.25, color=COLORS[sex], rasterized=True)
        axis.plot(limits, limits, color="black", linewidth=1)
        for offset in [-8, 8]:
            axis.plot(limits, np.array(limits)+offset, color="#777777", linestyle="--", linewidth=.8)
        axis.set(xlabel="Chronological age (years)", ylabel="BBA (years)",
                 xlim=limits, ylim=limits, title=f"{sex}  n={len(selected):,}")
    export(figure, "02_年龄预测",
        "横轴为实际年龄，纵轴为BBA。实线表示BBA与实际年龄相同，虚线为±8岁边界。",
        "BBA versus chronological age in men and women. The solid line indicates equality; the dashed lines mark the ±8-year bounds.",
        ["main_oof.csv"])

    figure, axis = plt.subplots(figsize=(7.2, 4.4))
    for sex, style in [("All", "-"), ("Men", "--"), ("Women", "-.")]:
        selected = coverage.loc[coverage.scheme.eq("Main") & coverage.sex.eq(sex)]
        axis.plot(selected.tolerance_years, selected.coverage, color=COLORS[sex], linestyle=style,
                  linewidth=2, label=sex)
    axis.axvline(8, color="#777777", linestyle="--", linewidth=.8)
    axis.axhline(.85, color="#777777", linestyle=":", linewidth=.8)
    axis.set(xlabel="Allowed absolute age error (years)", ylabel="Held-out coverage", xlim=(1, 20), ylim=(0, 1))
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.legend(frameon=False)
    export(figure, "03_容许误差与覆盖率",
        "主分析的容许误差与覆盖率，±8岁为探索性范围，85%为研究者提出的目标。",
        "Primary coverage across tolerances. The revised ±8-year tolerance is exploratory. The 85% reference is an investigator-proposed target.", ["coverage_by_tolerance.csv"])

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    x = np.arange(3)
    for position, (scheme, color, title) in enumerate([
        ("Main", "#315C78", "Five-fold validation"),
        ("Temporal", "#B1855A", "Temporal hold-out")]):
        selected = metrics.loc[metrics.scheme.eq(scheme) & metrics.model.eq("MAESelected")].set_index("sex").loc[["All", "Men", "Women"]]
        for axis, variable in zip(axes, ["within8", "mae"]):
            values = selected[variable].to_numpy()
            bars = axis.bar(x+(position-.5)*.36, values, width=.34, color=color, label=title)
            for bar, value in zip(bars, values):
                axis.text(bar.get_x()+bar.get_width()/2, value, f"{value:.1%}" if variable == "within8" else f"{value:.2f}", ha="center", va="bottom", fontsize=12)
    for axis in axes:
        axis.set_xticks(x, ["All", "Men", "Women"])
        axis.legend(frameon=False, fontsize=12)
    axes[0].set(ylabel="Coverage within ±8 years", ylim=(0, 1))
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set(ylabel="MAE (years)", ylim=(0, 11.5))
    export(figure, "04_主分析与时间验证",
        f"主分析患者数{len(main):,}，时间留出患者数{len(temporal):,}。时间验证在2020至2021年训练，2022年测试，关联的验证组跨时间保持分离。",
        f"Primary n={len(main):,}, temporal test n={len(temporal):,}. Temporal models train on 2020–2021 and test on 2022, with linked validation groups kept separate.", ["prediction_metrics.csv"])

    ranked = importance.loc[importance.feature.isin(FEATURE_LABELS)].sort_values(
        ["sex", "increase_mae", "feature"], ascending=[True, False, True]).copy()
    ranked.insert(1, "rank", ranked.groupby("sex").cumcount() + 1)
    ranked.insert(3, "label_en", ranked.feature.map(FEATURE_LABELS))
    ranked.to_csv(TABLES / "permutation_importance_ranked.csv", index=False, encoding="utf-8-sig")
    for grouped, key in [(False, "05_单项置换重要性"), (True, "06_联合置换重要性")]:
        figure, axes = plt.subplots(1, 2, figsize=(10, 4.5 if not grouped else 3.3))
        labels = ({"lumbar_group": "Five lumbar\nmeasures jointly",
                   "hip_group": "Two hip\nmeasures jointly"} if grouped else FEATURE_LABELS)
        for axis, sex in zip(axes, ["Men", "Women"]):
            selected = (importance.loc[importance.sex.eq(sex) & importance.feature.isin(labels)].sort_values("increase_mae")
                        if grouped else ranked.loc[ranked.sex.eq(sex)].iloc[::-1])
            assert len(selected) == len(labels) and selected.feature.is_unique
            axis.barh(selected.feature.map(labels), selected.increase_mae, color=COLORS[sex], alpha=.85)
            for index, row in enumerate(selected.itertuples()):
                axis.plot([row.fold_min, row.fold_max], [index, index], color="black", linewidth=1)
            axis.axvline(0, color="#777777", linewidth=.8)
            axis.set(xlabel="Increase in MAE after permutation (years)", title=sex)
        figure.suptitle("Joint permutation of lumbar and hip measures" if grouped else
                        "Permutation importance of the seven BBA inputs")
        if grouped:
            caption_zh = "腰椎组和髋部组的联合置换重要性。横线为五折均值的最小至最大范围。组内各列使用同一患者置换顺序。"
            caption_en = "Joint held-out permutation importance for lumbar and hip measures. Lines show the minimum–maximum fold means. Columns within a group use the same patient permutation."
            source_table = "permutation_importance.csv"
        else:
            caption_zh = "按外折留出集置换后MAE增量由高到低展示七项BBA输入。横线为五折均值的最小至最大范围。"
            caption_en = "Seven BBA inputs ranked by increase in held-out MAE after permutation. Lines show the minimum–maximum fold means."
            source_table = "permutation_importance_ranked.csv"
        export(figure, key, caption_zh, caption_en, [source_table])

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for axis, sex in zip(axes, ["Men", "Women"]):
        selected = main.loc[main.sex.eq(sex)]
        values = [selected.loc[selected.bbaa_quartile.eq(quartile), "bbaa"].to_numpy() for quartile in ["Q1", "Q2", "Q3", "Q4"]]
        axis.boxplot(values, tick_labels=["Q1", "Q2", "Q3", "Q4"], showfliers=False, patch_artist=True,
                     boxprops={"facecolor": COLORS[sex], "alpha": .65}, medianprops={"color": "black"})
        axis.axhline(0, color="#777777", linestyle=":", linewidth=.8)
        axis.set(ylabel="BBAA (years)", title=sex)
    export(figure, "07_BBAA四分位分布",
        "男女性分别按折外BBAA分为四组。箱体为四分位距，须按1.5倍四分位距规则确定，离群点仅从图中省略，分析保留全部患者。",
        "Sex-specific quartiles of out-of-fold BBAA. Boxes are interquartile ranges and whiskers use 1.5 IQR. Outlying points are omitted from display only.", ["main_oof.csv", "main_quartile_cutpoints.csv"])

    for table, key, quartile in [(continuous, "08_连续BBAA调整关联", False), (quartiles, "09_Q4相对Q1调整差异", True)]:
        figure, axes = plt.subplots(1, 2, figsize=(11, 6.5))
        for axis, sex in zip(axes, ["Men", "Women"]):
            selected = table.loc[table.sex.eq(sex) & table.family.eq("primary")].copy()
            if quartile:
                selected = selected.loc[selected.quartile.eq("Q4")]
            selected = selected.iloc[::-1]
            values = selected.standardized_beta.to_numpy()
            axis.errorbar(values, np.arange(len(selected)), xerr=np.vstack([
                values-selected.standardized_ci_low, selected.standardized_ci_high-values]),
                fmt="o", color=COLORS[sex], markersize=4, capsize=2, linewidth=1)
            axis.set_yticks(np.arange(len(selected)), selected.label)
            axis.axvline(0, color="#777777", linewidth=.8)
            axis.set(xlabel="Standardized group difference" if quartile else "Standardized effect per SD BBAA",
                     title=sex)
        export(figure, key,
            "调整年龄及平方、调查年份，实验室指标另调BMI。区间为关联验证组CR1稳健95%区间，条件于已保存的折外BBAA。对数结局在变换后尺度标准化。",
            "Adjusted for age, age squared and survey year, with BMI additionally included for laboratory outcomes. Intervals are validation-group CR1 95% intervals conditional on fixed OOF BBAA. Log outcomes are standardized on the transformed scale.",
            ["bbaa_quartile_adjusted.csv" if quartile else "bbaa_continuous_adjusted.csv"])

    rows = []
    bins = [-np.inf, 40, 49, 59, 69, 79, np.inf]
    age_labels = ["≤40", "41–49", "50–59", "60–69", "70–79", "≥80"]
    for name, group in main.groupby(pd.cut(main.age, bins=bins, labels=age_labels), observed=True):
        errors = group.bba-group.age
        rows.append({"age_band": str(name), "n": len(group), "mae": errors.abs().mean(),
                     "mean_bias": errors.mean(), "within8": errors.abs().le(8).mean()})
    age_summary = pd.DataFrame(rows)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    axes[0].bar(age_summary.age_band, age_summary.within8, color="#315C78")
    axes[0].set(ylabel="Coverage within ±8 years", ylim=(0, 1))
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    for position, row in enumerate(age_summary.itertuples()):
        axes[0].text(position, row.within8+.025, f"n={row.n:,}", ha="center", fontsize=11)
    axes[1].bar(age_summary.age_band, age_summary.mean_bias, color="#B1855A")
    axes[1].axhline(0, color="#777777", linewidth=.8)
    axes[1].set(ylabel="Mean prediction bias (years)")
    for axis in axes:
        axis.set(xlabel="Chronological age band (years)")
    export(figure, "10_年龄段误差诊断",
        "年龄分层仅用于误差诊断。宽容许误差会使狭窄年龄段的覆盖率偏高，分层覆盖率应结合该年龄段的常数预测基线理解。",
        "Age bands diagnose error patterns. Broad tolerances can produce high coverage within narrow age bands, so band-specific coverage needs an age-band constant baseline.", ["main_oof.csv", "age_band_diagnostics.csv"])
    age_summary.to_csv(TABLES / "age_band_diagnostics.csv", index=False, encoding="utf-8-sig")

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.7), layout="constrained")
    fields = [f"bmd_{site}_provisional" for site in SITES]
    for axis, sex in zip(axes, ["Men", "Women"]):
        selected = people.loc[people.sex.eq(sex)]
        image = axis.imshow(selected[fields].corr(), vmin=-1, vmax=1, cmap="RdBu_r")
        axis.set_xticks(np.arange(7), SITE_EN, rotation=55, ha="right")
        axis.set_yticks(np.arange(7), SITE_EN)
        axis.set_title(sex)
        for i in range(7):
            for j in range(7):
                value = selected[fields].corr().iloc[i, j]
                axis.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=11,
                          color="white" if abs(value) > .65 else "black")
    figure.colorbar(image, ax=axes.ravel().tolist(), shrink=.7, label="Pearson r")
    export(figure, "11_BMD部位相关性",
        "七项BMD的Pearson相关性。腰椎分节与总腰椎存在区域重叠和共享信息，置换重要性受其相关性影响。",
        "Pearson correlations among seven BMD measures. Vertebral and total-lumbar measures overlap anatomically and share information, which affects permutation importance.", ["association_people.csv"])


def relationship_figures(people):
    rows = []
    for sex in ["Men", "Women"]:
        group = people.loc[people.sex.eq(sex)]
        for measure in ["BMD", "T", "Z"]:
            figure, axes = plt.subplots(3, 3, figsize=(10.4, 8.4))
            for axis, site, site_label in zip(axes.flat, SITES, SITE_EN):
                variable = f"bmd_{site}_provisional" if measure == "BMD" else f"{measure.lower()}_{site}_recorded"
                selected = group[[variable, "bba", "final_validation_group"]].dropna()
                bba_axis = "BBA (years)"
                if measure == "BMD":
                    x_column, y_column = "bba", variable
                    x_label, y_label = bba_axis, "BMD (g/cm²)"
                    x_axis, y_axis, slope_unit = "BBA", "BMD", "g/cm² per year"
                else:
                    x_column, y_column = variable, "bba"
                    x_label, y_label = f"{measure}-score", bba_axis
                    x_axis, y_axis, slope_unit = measure, "BBA", f"years per {measure}-score unit"
                x = selected[x_column].to_numpy(float)
                y = selected[y_column].to_numpy(float)
                design = sm.add_constant(x)
                fitted = sm.OLS(y, design).fit(cov_type="cluster", cov_kwds={
                    "groups": selected.final_validation_group, "use_correction": True}, use_t=True)
                lower_display, upper_display = np.quantile(x, [.01, .99])
                grid = np.linspace(lower_display, upper_display, 120)
                interval = fitted.get_prediction(sm.add_constant(grid)).summary_frame()
                axis.scatter(x, y, s=4, alpha=.18, color=COLORS[sex], rasterized=True)
                axis.plot(grid, interval["mean"], color="black", linewidth=1)
                axis.fill_between(grid, interval.mean_ci_lower, interval.mean_ci_upper, color="#777777", alpha=.22)
                axis.set(title=site_label, xlabel=x_label, ylabel=y_label)
                axis.text(.03, .97, f"n={len(selected):,}", transform=axis.transAxes, va="top", fontsize=11)
                low, high = fitted.conf_int()[1]
                rows.append({"sex": sex, "measure": measure, "site": site, "n": len(selected),
                    "validation_groups": selected.final_validation_group.nunique(),
                    "x_axis": x_axis, "y_axis": y_axis, "slope_unit": slope_unit,
                    "slope": fitted.params[1], "slope_ci_low": low, "slope_ci_high": high,
                    "p_value_descriptive": fitted.pvalues[1], "pearson_r": stats.pearsonr(x, y).statistic,
                    "interpretation": "descriptive calculation-related association because BBA contains BMD inputs and T/Z are derived measures",
                    "interval_method": "validation-group CR1 t mean confidence interval conditional on fixed OOF BBA"})
            for axis in axes.flat[7:]:
                axis.remove()
            figure.suptitle(f"{sex}  {measure} and BBA", y=1.02)
            direction_zh = "横轴为BBA，纵轴为BMD。" if measure == "BMD" else f"横轴为{measure}值，纵轴为BBA。"
            direction_en = f"The horizontal axis is {x_label}, and the vertical axis is {y_label}. "
            export(figure, f"关系_{sex}_{measure}",
                direction_zh + "全部有效记录用于拟合和散点显示。拟合线与关联验证组CR1稳健95%均值区间绘制至横轴变量的第1至99百分位。该图反映与BBA构造有关的描述性关系。",
                direction_en + "All valid records enter the fit and scatter display. Lines and validation-group CR1 95% mean intervals are drawn over the horizontal variable's 1st–99th percentiles. The fitted relationships are descriptive and reflect how BBA is constructed.",
                ["association_people.csv", "bmd_t_z_bba_relationships.csv"])
    return rows


def run():
    configure_fonts()
    FIGURES.mkdir(exist_ok=True)
    people = pd.read_csv(TECH / "association_people.csv", low_memory=False)
    main = pd.read_csv(TECH / "main_oof.csv")
    temporal = pd.read_csv(TECH / "temporal_oof.csv")
    baseline = pd.read_csv(INPUT, low_memory=False)
    metrics = pd.read_csv(TABLES / "prediction_metrics.csv")
    coverage = pd.read_csv(TABLES / "coverage_by_tolerance.csv")
    importance = pd.read_csv(TABLES / "permutation_importance.csv")
    continuous = pd.read_csv(TABLES / "bbaa_continuous_adjusted.csv")
    quartiles = pd.read_csv(TABLES / "bbaa_quartile_adjusted.csv")
    protocol = cohort_flow()
    assert len(people) == len(main)
    if protocol is not None:
        assert len(main) == protocol["included_patients"]
    assert people.record_id.is_unique and people.person_id_rules.is_unique
    assert set(people.record_id) == set(main.record_id)
    scope_metrics(baseline, main)
    main_figures(people, main, temporal, metrics, coverage, importance, continuous, quartiles, protocol)
    relationships = relationship_figures(people)
    assert len(relationships) == 42
    pd.DataFrame(relationships).to_csv(TABLES / "bmd_t_z_bba_relationships.csv", index=False, encoding="utf-8-sig")
    (TECH / "figure_catalogue.json").write_text(json.dumps(CATALOGUE, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"figure_groups": len(CATALOGUE), "png_files": len(CATALOGUE),
                      "pdf_files": len(CATALOGUE), "relationship_panels": 42}), flush=True)


if __name__ == "__main__":
    run()
