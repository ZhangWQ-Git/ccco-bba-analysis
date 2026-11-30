"""Model families used by the final BBA analysis."""
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def specifications(seed):
    return {
        'Ridge': (Pipeline([('scaler', StandardScaler()), ('ridge', Ridge())]),
                  {'ridge__alpha': [0.1, 10, 1000]}),
        'RandomForest': (RandomForestRegressor(n_estimators=500, max_features=1.0,
            random_state=seed, n_jobs=2), {'min_samples_leaf': [5, 15]}),
        'HistGradientBoosting': (HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05,
            early_stopping=False, random_state=seed), {'max_leaf_nodes': [7, 15], 'l2_regularization': [1, 10]})}
