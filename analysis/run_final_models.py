"""Estimate BBA and calculate BBAA from seven BMD inputs.

All preprocessing, hyperparameter selection, and age calibration occur within
outer training partitions. Mean absolute error selects the primary models.
The separate ±8-year selection is exploratory.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib
import importlib.metadata
import json
import math
import os

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import make_scorer, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


from analysis_paths import INPUT as SOURCE, TABLES, TECH, cohort_flow
from model_families import specifications as base_specifications
FEATURES = [f'bmd_{site}_provisional' for site in
            ['l1', 'l2', 'l3', 'l4', 'lumbar_total', 'femoral_neck', 'total_hip']]
SEX_LABELS = {1: 'Men', 2: 'Women'}
FAMILY_NAMES = ['Ridge', 'RandomForest', 'HistGradientBoosting', 'Huber', 'AbsoluteHGB']
MODEL_NAMES = ['TrainingMean', 'TrainingMedian', *FAMILY_NAMES, 'MAESelected', 'Coverage8Selected']


def save_csv(frame, destination):
    temporary = destination.with_suffix('.tmp.csv')
    frame.to_csv(temporary, index=False, encoding='utf-8-sig')
    os.replace(temporary, destination)


def specifications(seed):
    """沿用已有岭回归、随机森林和梯度提升，再加入两类稳健估计。"""
    families = base_specifications(seed)
    families.update({
        'Huber': (
            Pipeline([('scaler', StandardScaler()),
                      ('huber', HuberRegressor(alpha=.0001, max_iter=2000))]),
            {'huber__epsilon': [1.1, 1.35, 1.9]}),
        'AbsoluteHGB': (
            HistGradientBoostingRegressor(loss='absolute_error', max_iter=200,
                learning_rate=.05, early_stopping=False, random_state=seed),
            {'max_leaf_nodes': [7, 15], 'l2_regularization': [1, 10]})})
    return families


def within8(truth, prediction):
    return float((np.abs(truth - prediction) <= 8).mean())


def fit_task(data, scheme, sex_code, fold, training_index, testing_index, protocol):
    training = data.loc[training_index].copy()
    testing = data.loc[testing_index].copy()
    assert training.person_id_rules.is_unique and testing.person_id_rules.is_unique
    assert set(training.person_id_rules).isdisjoint(testing.person_id_rules)
    assert set(training.final_validation_group).isdisjoint(testing.final_validation_group)
    label = SEX_LABELS[sex_code]
    directory = TECH / 'model_tasks' / scheme / label / f'fold_{fold}'
    directory.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256(json.dumps({
        'protocol': protocol, 'scheme': scheme, 'sex': sex_code, 'fold': fold,
        'training_ids': training.record_id.tolist(),
        'test_ids': testing.record_id.tolist()}, sort_keys=True).encode()).hexdigest()
    completion = directory / 'completed.json'
    if completion.exists():
        cached = json.loads(completion.read_text())
        if cached['signature'] == signature and all(
                hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest
                for name, digest in cached['files'].items()):
            print(f'{scheme} {label} fold {fold} cached', flush=True)
            return directory

    seed = protocol['seed'] + sex_code * 100 + fold
    X = training[FEATURES].to_numpy(float)
    y = training.analysis_age.to_numpy(float)
    Xtest = testing[FEATURES].to_numpy(float)
    inner = list(GroupKFold(3, shuffle=True, random_state=seed + 1000).split(
        X, y, groups=training.final_validation_group))
    for train, test in inner:
        assert set(training.iloc[train].person_id_rules).isdisjoint(training.iloc[test].person_id_rules)
        assert set(training.iloc[train].final_validation_group).isdisjoint(
            training.iloc[test].final_validation_group)
    families = specifications(seed)
    candidates = []
    for family, (estimator, grid) in families.items():
        search = GridSearchCV(estimator, grid,
            scoring={'mae': 'neg_mean_absolute_error', 'coverage8': make_scorer(within8)},
            cv=inner, refit=False, n_jobs=1, error_score='raise')
        search.fit(X, y)
        for index, parameters in enumerate(search.cv_results_['params']):
            candidates.append({'family': family, 'parameters': parameters,
                'inner_mae': float(-search.cv_results_['mean_test_mae'][index]),
                'inner_coverage8': float(search.cv_results_['mean_test_coverage8'][index])})
    family_best = {family: min((row for row in candidates if row['family'] == family),
                              key=lambda row: row['inner_mae']) for family in families}
    selected = min(candidates, key=lambda row: row['inner_mae'])
    coverage_selected = min(candidates, key=lambda row: (-row['inner_coverage8'], row['inner_mae']))
    choices = {**family_best, 'MAESelected': selected, 'Coverage8Selected': coverage_selected}
    predictions = {'TrainingMean': np.repeat(y.mean(), len(testing)),
                   'TrainingMedian': np.repeat(np.median(y), len(testing))}
    fitted = {}
    estimators = {}
    for name, choice in choices.items():
        key = json.dumps([choice['family'], choice['parameters']], sort_keys=True)
        if key not in fitted:
            estimator = clone(families[choice['family']][0]).set_params(**choice['parameters'])
            estimator.fit(X, y)
            fitted[key] = estimator
        estimators[name] = fitted[key]
        predictions[name] = estimators[name].predict(Xtest)

    # 年龄校准仅使用外折训练患者的内部折外预测。
    # 已选参数在该外折训练集上固定，未使用外折测试年龄选择参数。
    estimator = estimators['MAESelected']
    training_oof = cross_val_predict(clone(estimator), X, y, cv=inner, n_jobs=1)
    intercept, slope = np.linalg.lstsq(
        np.column_stack([np.ones(len(y)), y]), training_oof, rcond=None)[0]
    result = testing[['record_id', 'person_id_rules', 'final_validation_group', 'analysis_age']].copy()
    result = result.rename(columns={'analysis_age': 'age'})
    result['sex'], result['sex_code'] = label, sex_code
    result['scheme'], result['outer_fold'] = scheme, fold
    result['bba'] = predictions['MAESelected']
    result['expected_bba'] = intercept + slope * result.age
    result['bbaa'] = result.bba - result.expected_bba
    result['delta_age'] = result.bba - result.age
    for name, values in predictions.items():
        result[f'prediction_{name}'] = values
    save_csv(result, directory / 'predictions.csv')
    save_csv(pd.DataFrame({'record_id': training.record_id,
        'person_id_rules': training.person_id_rules,
        'final_validation_group': training.final_validation_group, 'age': y,
        'training_oof_bba': training_oof,
        'training_bbaa': training_oof - (intercept + slope * y)}), directory / 'training_oof.csv')
    for name, model in estimators.items():
        joblib.dump(model, directory / f'{name}.joblib', compress=3)
    selection = {'scheme': scheme, 'sex': label, 'sex_code': sex_code, 'outer_fold': fold,
        'training_n': len(training), 'test_n': len(testing), 'selected': selected,
        'coverage8_selected': coverage_selected, 'family_best': family_best,
        'calibration_intercept': float(intercept), 'calibration_slope': float(slope),
        'training_ids': training.record_id.tolist(), 'test_ids': testing.record_id.tolist(),
        'validation_group_field': 'final_validation_group',
        'inner_folds': [{'training_ids': training.iloc[a].record_id.tolist(),
                         'test_ids': training.iloc[b].record_id.tolist()} for a, b in inner]}
    (directory / 'selection.json').write_text(json.dumps(selection, ensure_ascii=False, indent=2))
    save_csv(pd.DataFrame([{**row, 'parameters': json.dumps(row['parameters'], sort_keys=True)}
                          for row in candidates]), directory / 'inner_search.csv')

    if scheme == 'Main':
        base_error = np.abs(predictions['MAESelected'] - result.age.to_numpy()).mean()
        positions = {feature: [index] for index, feature in enumerate(FEATURES)}
        positions.update({'lumbar_group': list(range(5)), 'hip_group': [5, 6]})
        rng = np.random.default_rng(seed + 10000)
        importance = []
        for feature, indices in positions.items():
            for repeat in range(protocol['permutation_repeats']):
                altered = Xtest.copy()
                order = rng.permutation(len(testing))
                # 整体置换时各列共用顺序，保留组内BMD之间的相关结构。
                altered[:, indices] = Xtest[order][:, indices]
                changed_error = np.abs(estimator.predict(altered) - result.age.to_numpy()).mean()
                importance.append({'sex': label, 'outer_fold': fold, 'feature': feature,
                    'repeat': repeat + 1, 'scoring_patients': len(testing),
                    'baseline_mae': float(base_error), 'permuted_mae': float(changed_error),
                    'increase_mae': float(changed_error - base_error)})
        save_csv(pd.DataFrame(importance), directory / 'permutation.csv')
    files = [path for path in directory.iterdir() if path.is_file() and path.name != completion.name]
    completion.write_text(json.dumps({'signature': signature,
        'files': {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}}, indent=2))
    print(json.dumps({'scheme': scheme, 'sex': label, 'fold': fold, 'selected': selected,
        'test_n': len(result), 'mae': float(np.abs(result.bba - result.age).mean()),
        'within8': float((np.abs(result.bba - result.age) <= 8).mean())}), flush=True)
    return directory


def metric_rows(frame):
    rows = []
    for sex, group in [('All', frame), *list(frame.groupby('sex'))]:
        for name in MODEL_NAMES:
            truth = group.age.to_numpy(float)
            prediction = group[f'prediction_{name}'].to_numpy(float)
            errors = prediction - truth
            absolute = np.abs(errors)
            row = {'scheme': frame.scheme.iloc[0], 'sex': sex, 'model': name, 'n': len(group),
                'mae': float(absolute.mean()), 'rmse': float(np.sqrt(np.mean(errors ** 2))),
                'r2': float(r2_score(truth, prediction)), 'mean_bias': float(errors.mean()),
                'pearson_r': float(stats.pearsonr(truth, prediction).statistic)
                    if np.ptp(prediction) > 0 else np.nan,
                'q85_absolute_error': float(np.sort(absolute)[math.ceil(.85 * len(group)) - 1])}
            for tolerance in [5, 8, 10, 12, 13, 15]:
                hits = int((absolute <= tolerance).sum())
                row[f'hits{tolerance}'] = hits
                row[f'within{tolerance}'] = hits / len(group)
            rows.append(row)
    return rows



def age_source_sensitivity(data, predictions):
    """Evaluate the same main OOF predictions by recorded age provenance."""
    columns = ['record_id', 'age_confirmation_current', 'age_historically_model_suggested']
    evaluated = predictions.merge(data[columns], on='record_id', validate='one_to_one')
    scopes = {
        'AllFinalPatients': np.ones(len(evaluated), dtype=bool),
        'ExcludeHistoricallyModelSuggestedAge': ~evaluated.age_historically_model_suggested,
        'HistoricallyModelSuggestedAgeNowConfirmed': evaluated.age_historically_model_suggested,
        'CurrentAgeConfirmation': evaluated.age_confirmation_current,
    }
    rows = []
    for scope, mask in scopes.items():
        subset = evaluated.loc[mask]
        if subset.empty:
            continue
        for row in metric_rows(subset):
            row.update({'age_source_scope': scope,
                'interpretation': 'fixed full-cohort main OOF predictions; no retraining or model reselection'})
            rows.append(row)
    save_csv(pd.DataFrame(rows), TABLES / 'age_source_sensitivity.csv')


def aggregate(data, directories, schemes, protocol):
    metric_output, coverage, interval_rows = [], [], []
    for scheme in schemes:
        paths = sorted(path for path in directories if scheme in path.parts)
        frame = pd.concat([pd.read_csv(path / 'predictions.csv') for path in paths], ignore_index=True)
        assert frame.record_id.is_unique and frame.person_id_rules.is_unique
        if scheme == 'Main':
            assert len(frame) == len(data) and set(frame.record_id) == set(data.record_id)
            assert frame.groupby('final_validation_group').outer_fold.nunique().eq(1).all()
        frame['bbaa_quartile'] = ''
        cutpoints = []
        for sex, group in frame.groupby('sex'):
            values = group.bbaa.to_numpy()
            origin = 'sex-specific complete OOF BBAA'
            cutoff_n = len(group)
            if scheme == 'Temporal':
                directory = next(path for path in paths if sex in path.parts)
                training = pd.read_csv(directory / 'training_oof.csv')
                values = training.training_bbaa.to_numpy()
                cutoff_n = len(training)
                origin = 'training-only inner OOF BBAA'
            cuts = np.quantile(values, [.25, .5, .75])
            assert len(np.unique(cuts)) == 3, 'Tied quartile boundaries require a documented grouped rule'
            frame.loc[group.index, 'bbaa_quartile'] = pd.cut(group.bbaa,
                [-np.inf, *cuts, np.inf], labels=['Q1', 'Q2', 'Q3', 'Q4']).astype(str)
            cutpoints.append({'scheme': scheme, 'sex': sex, 'cutoff_n': cutoff_n,
                'q25': cuts[0], 'q50': cuts[1], 'q75': cuts[2], 'origin': origin,
                **{f'{name}_n': int(frame.loc[group.index, 'bbaa_quartile'].eq(name).sum())
                   for name in ['Q1', 'Q2', 'Q3', 'Q4']}})
        frame = frame.sort_values('record_id').reset_index(drop=True)
        save_csv(frame, TECH / f'{scheme.lower()}_oof.csv')
        save_csv(pd.DataFrame(cutpoints), TABLES / f'{scheme.lower()}_quartile_cutpoints.csv')
        metric_output.extend(metric_rows(frame))
        for sex, group in [('All', frame), *list(frame.groupby('sex'))]:
            absolute = np.abs(group.bba - group.age).to_numpy()
            for tolerance in range(1, 21):
                hits = int((absolute <= tolerance).sum())
                coverage.append({'scheme': scheme, 'sex': sex, 'n': len(group),
                    'tolerance_years': tolerance, 'hits': hits, 'coverage': hits / len(group)})
            parts = pd.DataFrame({'validation_group': group.final_validation_group.to_numpy(),
                'error': absolute, 'hit8': absolute <= 8, 'one': 1})
            sums = parts.groupby('validation_group')[['error', 'hit8', 'one']].sum().to_numpy(float)
            rng = np.random.default_rng(protocol['seed'] + len(group))
            draws = []
            for _ in range(2000):
                sample = sums[rng.integers(len(sums), size=len(sums))].sum(axis=0)
                draws.append([sample[0] / sample[2], sample[1] / sample[2]])
            bounds = np.quantile(draws, [.025, .975], axis=0)
            interval_rows.append({'scheme': scheme, 'sex': sex, 'n': len(group),
                'mae': float(absolute.mean()), 'mae_ci_low': bounds[0, 0], 'mae_ci_high': bounds[1, 0],
                'within8': float((absolute <= 8).mean()),
                'within8_ci_low': bounds[0, 1], 'within8_ci_high': bounds[1, 1],
                'bootstrap_iterations': 2000, 'validation_groups': len(sums),
                'method': 'validation-group cluster resampling conditional on fixed saved held-out predictions'})
        if scheme == 'Main':
            age_source_sensitivity(data, frame)
            save_csv(frame[['record_id', 'person_id_rules', 'final_validation_group',
                            'sex', 'sex_code', 'age', 'outer_fold']],
                     TECH / 'main_fold_assignments.csv')
            combined = data.merge(frame.drop(columns=['person_id_rules', 'final_validation_group']),
                                  on='record_id', validate='one_to_one')
            save_csv(combined, TECH / 'cohort_with_bba.csv')
            importance = pd.concat([pd.read_csv(path / 'permutation.csv') for path in paths], ignore_index=True)
            save_csv(importance, TECH / 'permutation_raw.csv')
            fold_means = importance.groupby(['sex', 'feature', 'outer_fold']).agg(
                increase_mae=('increase_mae', 'mean'), scoring_patients=('scoring_patients', 'first')).reset_index()
            summary = []
            for (sex, feature), group in fold_means.groupby(['sex', 'feature']):
                summary.append({'sex': sex, 'feature': feature,
                    'increase_mae': float(np.average(group.increase_mae, weights=group.scoring_patients)),
                    'fold_min': float(group.increase_mae.min()), 'fold_max': float(group.increase_mae.max()),
                    'interpretation': 'held-out permutation sensitivity; fold range is not a confidence interval'})
            save_csv(pd.DataFrame(summary), TABLES / 'permutation_importance.csv')
    save_csv(pd.DataFrame(metric_output), TABLES / 'prediction_metrics.csv')
    save_csv(pd.DataFrame(coverage), TABLES / 'coverage_by_tolerance.csv')
    save_csv(pd.DataFrame(interval_rows), TABLES / 'prediction_intervals.csv')
    print(pd.DataFrame(metric_output).loc[lambda frame:
        frame.model.isin(['TrainingMean', 'TrainingMedian', 'MAESelected', 'Coverage8Selected'])
        & frame.sex.eq('All')].to_string(index=False), flush=True)


def run():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--schemes', nargs='+', choices=['Main', 'Temporal'], default=['Main', 'Temporal'])
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=20261115)
    args = parser.parse_args()
    assert 1 <= args.workers <= 4 and len(set(args.schemes)) == len(args.schemes)
    data = pd.read_csv(SOURCE, low_memory=False).reset_index(drop=True)
    assert data.record_id.is_unique and data.person_id_rules.is_unique
    assert data.final_validation_group.notna().all()
    assert data.groupby('final_validation_group').analysis_sex.nunique().eq(1).all()
    assert data.analysis_sex.isin([1, 2]).all()
    assert data.age_label_eligible.eq(True).all()
    for field in ['age_confirmation_current', 'age_historically_model_suggested']:
        assert data[field].isin([True, False]).all()
    assert data.loc[data.age_historically_model_suggested, 'age_confirmation_current'].all()
    assert np.isfinite(data.analysis_age.to_numpy(float)).all()
    assert np.isfinite(data[FEATURES].to_numpy(float)).all()
    assert data[FEATURES].gt(0).all().all() and data[FEATURES].le(3).all().all()
    assert data.groupby('analysis_sex').final_validation_group.nunique().ge(15).all()
    cohort_definition = cohort_flow()
    TECH.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    family_grids = {family: grid for family, (_, grid) in specifications(args.seed).items()}
    protocol = {'version': 1, 'seed': args.seed, 'n': len(data), 'unit': 'one selected record per patient',
        'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'candidate_library_sha256': hashlib.sha256(Path(__file__).with_name('model_families.py').read_bytes()).hexdigest(),
        'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'features': FEATURES, 'target': 'recorded or independently confirmed chronological age',
        'outer_folds': 5, 'inner_folds': 3, 'selection_metric': 'MAE',
        'validation_group_field': 'final_validation_group',
        'validation': 'GroupKFold at both levels, keeping unresolved shared-identifier patients together',
        'family_grids': family_grids, 'permutation_repeats': 50,
        'bbaa': 'outer BBA minus expected BBA from training-inner-OOF age calibration',
        'bbaa_formula': 'BBAA = BBA - (calibration_intercept + calibration_slope * chronological_age)',
        'bbaa_calibration': 'selected parameters frozen in outer training; calibration from training inner OOF predictions',
        'coverage8_selection': 'exploratory separate output, not used to define primary BBA or BBAA',
        'temporal': 'survey_year 2020-2021 training; 2022 test; all test validation groups removed from training',
        'cohort_definition': cohort_definition,
        'interval_scope': 'conditional on saved held-out predictions; model-retraining uncertainty excluded',
        'age_source_sensitivity': 'same Main OOF predictions evaluated after excluding historically model-suggested ages, with current confirmation and historical-source subgroups also reported; no retraining or reselection',
        'exclusion_by_prediction_error': False}
    (TECH / 'frozen_model_protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2))
    tasks = []
    for scheme in args.schemes:
        for sex_code in [1, 2]:
            indices = data.index[data.analysis_sex.eq(sex_code)].to_numpy()
            if scheme == 'Main':
                for fold, (train, test) in enumerate(GroupKFold(5, shuffle=True,
                        random_state=args.seed + sex_code).split(indices,
                        groups=data.loc[indices, 'final_validation_group']), 1):
                    tasks.append((scheme, sex_code, fold, indices[train], indices[test]))
            else:
                train = indices[data.loc[indices, 'survey_year'].isin([2020, 2021])]
                test = indices[data.loc[indices, 'survey_year'].eq(2022)]
                train = train[~data.loc[train, 'final_validation_group'].isin(
                    data.loc[test, 'final_validation_group'])]
                assert data.loc[train, 'final_validation_group'].nunique() >= 15 and len(test) >= 2
                tasks.append((scheme, sex_code, 1, train, test))
    directories = []
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fit_task, data, *task, protocol) for task in tasks]
        for future in as_completed(futures):
            directories.append(future.result())
    aggregate(data, directories, args.schemes, protocol)
    environment = {name: importlib.metadata.version(name) for name in
                   ['numpy', 'scipy', 'pandas', 'scikit-learn', 'joblib']}
    (TECH / 'model_environment.json').write_text(json.dumps(environment, indent=2))
    print('FINAL_PATIENT_MODELS_READY', flush=True)


if __name__ == '__main__':
    run()
