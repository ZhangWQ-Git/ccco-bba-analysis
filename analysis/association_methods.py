"""Association definitions and calculation functions used in the final analysis."""
import numpy as np
import pandas as pd
import statsmodels.api as sm


ENDPOINTS = [
    ('height_cm', 'Height', '身高', 'cm', 'Anthropometry', False),
    ('weight_kg', 'Weight', '体重', 'kg', 'Anthropometry', False),
    ('bmi_recorded', 'BMI', 'BMI', 'kg/m²', 'Anthropometry', False),
    ('vitamin_d_25oh', '25-hydroxyvitamin D', '25羟维生素D', '原记录单位', 'Bone turnover', False),
    ('ctx', 'CTX', 'CTX', '原记录单位', 'Bone turnover', True),
    ('osteocalcin', 'Osteocalcin', '骨钙素', '原记录单位', 'Bone turnover', True),
    ('pinp', 'PINP', 'PINP', '原记录单位', 'Bone turnover', True),
    ('pth', 'PTH', 'PTH', '原记录单位', 'Bone turnover', True),
    ('creatinine', 'Creatinine', '肌酐', '原记录单位', 'Biochemistry', True),
    ('alp', 'ALP', '碱性磷酸酶', '原记录单位', 'Biochemistry', True),
    ('phosphate', 'Phosphate', '血磷', '原记录单位', 'Biochemistry', True),
    ('magnesium', 'Magnesium', '血镁', '原记录单位', 'Biochemistry', False),
    ('calcium', 'Calcium', '血钙', '原记录单位', 'Biochemistry', False),
]
EXPLORATORY = [
    ('systolic_bp_recorded', 'Systolic blood pressure', '收缩压', '原记录单位', 'Exploratory', False),
    ('diastolic_bp_recorded', 'Diastolic blood pressure', '舒张压', '原记录单位', 'Exploratory', False),
    ('glucose_recorded', 'Glucose', '血糖', '原记录单位', 'Exploratory', True),
]
BMD_FIELDS = [f'bmd_{site}_provisional' for site in
              ['l1', 'l2', 'l3', 'l4', 'lumbar_total', 'femoral_neck', 'total_hip']]
BMD_LABELS = ['L1 BMD', 'L2 BMD', 'L3 BMD', 'L4 BMD', 'Total lumbar BMD',
              'Femoral neck BMD', 'Total hip BMD']
DESCRIPTIVE = [('age', 'Chronological age', '登记年龄', '岁'),
               ('bba', 'BBA', '折外BBA', '岁'), ('bbaa', 'BBAA', '折外BBAA', '岁')]
DESCRIPTIVE += [(row[0], row[1], row[2], row[3]) for row in ENDPOINTS + EXPLORATORY]
DESCRIPTIVE += [(field, label, label, 'g/cm²（原报告待核）')
                for field, label in zip(BMD_FIELDS, BMD_LABELS)]


def attach_predictions(baseline, oof):
    expected = set(baseline.record_id)
    assert oof.record_id.is_unique and set(oof.record_id) == expected
    fields = ['record_id', 'sex', 'sex_code', 'age', 'outer_fold', 'bba', 'bbaa', 'bbaa_quartile']
    data = baseline.merge(oof[fields], on='record_id', how='inner', validate='one_to_one')
    assert len(data) == len(baseline)
    np.testing.assert_allclose(data.analysis_age, data.age, rtol=0, atol=1e-10)
    np.testing.assert_allclose(data.analysis_sex, data.sex_code, rtol=0, atol=0)
    assert np.isfinite(data[['age', 'bba', 'bbaa']].to_numpy()).all()
    assert data.bbaa_quartile.isin(['Q1', 'Q2', 'Q3', 'Q4']).all()
    return data


def model_data(people, endpoint, sensitivity):
    variable, _, _, _, category, log_scale = endpoint
    needed = ['age', 'bbaa', 'bbaa_quartile', variable]
    if category != 'Anthropometry':
        needed.append('bmi_recorded')
    selected = people.dropna(subset=needed).copy()
    if log_scale:
        selected = selected.loc[selected[variable].gt(0)].copy()
    value = selected[variable].to_numpy(float)
    if sensitivity == 'winsor_1_99':
        lower, upper = np.quantile(value, [.01, .99])
        value = np.clip(value, lower, upper)
    y = np.log(value) if log_scale else value
    age = selected.age - people.age.mean()
    base = pd.DataFrame({'const': 1.0, 'age_centered': age, 'age_centered_squared': age.pow(2)}, index=selected.index)
    if category != 'Anthropometry':
        base['bmi_centered'] = selected.bmi_recorded - people.bmi_recorded.mean()
    batch = selected.survey_year.where(selected.survey_year.isin([2020, 2021, 2022])).map(
        {2020: '2020', 2021: '2021', 2022: '2022'}).fillna('unknown')
    base = pd.concat([base, pd.get_dummies(batch, prefix='survey_year', drop_first=True, dtype=float)], axis=1)
    if sensitivity == 'female_menopause_raw_codes':
        raw_codes = selected.menopause_status_recorded
        codes = raw_codes.map({0.0: 'code0', 1.0: 'code1'})
        fallback = pd.Series(np.where(raw_codes.notna(), 'other_recorded', 'missing'), index=selected.index)
        codes = codes.fillna(fallback)
        base = pd.concat([base, pd.get_dummies(codes, prefix='menopause', drop_first=True, dtype=float)], axis=1)
    assert len(selected) > 40 and np.isfinite(y).all()
    assert np.isfinite(base.to_numpy()).all()
    return selected, y, base


def fit_continuous(people, endpoint, sensitivity='primary'):
    variable, english, chinese, unit, category, log_scale = endpoint
    selected, y, base = model_data(people, endpoint, sensitivity)
    sd = float(people.bbaa.std(ddof=1))
    design = base.copy()
    design['BBAA_per_SD'] = selected.bbaa / sd
    assert np.linalg.matrix_rank(design.to_numpy()) == design.shape[1]
    fit = sm.OLS(y, design).fit(cov_type='HC3')
    beta = float(fit.params['BBAA_per_SD'])
    lower, upper = map(float, fit.conf_int().loc['BBAA_per_SD'])
    y_sd = float(np.std(y, ddof=1))
    effect = np.expm1(np.array([beta, lower, upper])) * 100 if log_scale else np.array([beta, lower, upper])
    base_fit = sm.OLS(y, base).fit()
    row = {'sex': people.sex.iloc[0], 'sex_code': int(people.sex_code.iloc[0]),
        'outcome': variable, 'label': english, 'label_zh': chinese, 'unit': unit, 'category': category,
        'n': len(selected), 'term': 'BBAA_per_SD', 'beta': beta, 'ci_low': lower, 'ci_high': upper,
        'effect': float(effect[0]), 'effect_low': float(effect[1]), 'effect_high': float(effect[2]),
        'standardized_beta': beta / y_sd, 'standardized_ci_low': lower / y_sd,
        'standardized_ci_high': upper / y_sd, 'p_value': float(fit.pvalues['BBAA_per_SD']),
        'scale': 'percent_difference' if log_scale else 'raw_difference', 'bbaa_sd': sd,
        'analysis_outcome_sd': y_sd, 'covariates': ', '.join(base.columns[1:]),
        'sensitivity': sensitivity, 'family': 'exploratory' if category == 'Exploratory' else 'primary',
        'base_r_squared': float(base_fit.rsquared),
        'full_r_squared': float(fit.rsquared), 'delta_r_squared': float(fit.rsquared - base_fit.rsquared),
        'base_adjusted_r_squared': float(base_fit.rsquared_adj),
        'full_adjusted_r_squared': float(fit.rsquared_adj),
        'delta_adjusted_r_squared': float(fit.rsquared_adj - base_fit.rsquared_adj),
        'partial_r_squared': float((fit.rsquared - base_fit.rsquared) / (1 - base_fit.rsquared)),
        'r_squared_interpretation': 'same-complete-case in-sample association increment conditional on saved OOF BBAA',
        'interval_method': 'HC3 conditional on frozen OOF BBAA'}
    return row


def fit_quartiles(people, endpoint):
    variable, english, chinese, unit, category, log_scale = endpoint
    selected, y, base = model_data(people, endpoint, 'primary')
    design = base.copy()
    for quartile in ['Q2', 'Q3', 'Q4']:
        design[quartile] = selected.bbaa_quartile.eq(quartile).astype(float)
    assert np.linalg.matrix_rank(design.to_numpy()) == design.shape[1]
    fit = sm.OLS(y, design).fit(cov_type='HC3')
    contrast = np.zeros((3, len(design.columns)))
    for position, quartile in enumerate(['Q2', 'Q3', 'Q4']):
        contrast[position, design.columns.get_loc(quartile)] = 1
    global_p = float(fit.wald_test(contrast, scalar=True).pvalue)
    y_sd = float(np.std(y, ddof=1))
    rows = []
    for quartile in ['Q2', 'Q3', 'Q4']:
        beta = float(fit.params[quartile])
        lower, upper = map(float, fit.conf_int().loc[quartile])
        effect = np.expm1(np.array([beta, lower, upper])) * 100 if log_scale else np.array([beta, lower, upper])
        rows.append({'sex': people.sex.iloc[0], 'sex_code': int(people.sex_code.iloc[0]),
            'outcome': variable, 'label': english, 'label_zh': chinese, 'unit': unit, 'category': category,
            'n': len(selected), 'quartile': quartile, 'reference': 'Q1', 'beta': beta,
            'ci_low': lower, 'ci_high': upper, 'effect': float(effect[0]),
            'effect_low': float(effect[1]), 'effect_high': float(effect[2]),
            'standardized_beta': beta / y_sd, 'standardized_ci_low': lower / y_sd,
            'standardized_ci_high': upper / y_sd, 'p_value': float(fit.pvalues[quartile]),
            'global_p': global_p, 'scale': 'percent_difference' if log_scale else 'raw_difference',
            'family': 'exploratory' if category == 'Exploratory' else 'primary',
            'covariates': ', '.join(base.columns[1:]),
            'interval_method': 'HC3 conditional on frozen OOF BBAA',
            'contrast_interpretation': 'exploratory Q2-Q4 contrasts'})
    return rows
