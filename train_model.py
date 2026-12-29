"""Teaching simulation: ideal single-diode PV model (Rs=0, Rsh=infinite).
Parameters are illustrative; not measured or validated for a commercial module.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

ROOT = Path(__file__).resolve().parent
FEATURES = ['Irradiance', 'Temperature']


def pv_mpp(g, t):
    """Return Vmp, Imp, Pmp for illustrative 60-cell ideal diode model."""
    g, t = np.atleast_1d(np.asarray(g, float)), np.atleast_1d(np.asarray(t, float))
    if np.any(g <= 0) or np.any(t <= -273.15):
        raise ValueError('G must be positive and temperature above absolute zero')
    # Illustrative module assumptions: 60 cells, n=1.2, Isc_STC=8.5 A,
    # Voc_STC=37.5 V, alpha_Isc=0.0005 / deg C, beta_Voc=-0.12 V/deg C.
    a = 1.2 * 60 * 8.617333262e-5 * (t + 273.15)
    isc_ref_t = 8.5 * (1 + 0.0005 * (t - 25))
    voc_ref_t = 37.5 - 0.12 * (t - 25)
    i0 = isc_ref_t / np.expm1(voc_ref_t / a)
    il = isc_ref_t * g / 1000
    # At MPP: dP/dV = 0; solve by vectorized bisection.
    lo = np.zeros_like(g)
    hi = a * np.log1p(il / i0)
    for _ in range(45):
        v = (lo + hi) / 2
        derivative = il + i0 - i0 * np.exp(v/a) * (1 + v/a)
        lo = np.where(derivative > 0, v, lo)
        hi = np.where(derivative > 0, hi, v)
    vmp = (lo + hi) / 2
    imp = il - i0 * np.expm1(vmp/a)
    return vmp, imp, vmp * imp


def make_data(g, t):
    v, i, p = pv_mpp(g, t)
    return pd.DataFrame({'Irradiance': g, 'Temperature': t, 'Vmp': v, 'Imp': i, 'Pmp': p})


def metrics(y, pred):
    return {'MAE': float(mean_absolute_error(y, pred)),
            'RMSE': float(np.sqrt(mean_squared_error(y, pred))),
            'R2': float(r2_score(y, pred))}


def train_and_evaluate():
    # Fixed train/test design: independent random samples vs separate operating grid.
    rng = np.random.default_rng(42)
    train = make_data(rng.uniform(200, 1000, 800), rng.uniform(15, 65, 800))
    gg, tt = np.meshgrid(np.arange(200, 1001, 50), np.arange(15, 66, 5))
    test = make_data(gg.ravel(), tt.ravel())
    X_train, y_train = train[FEATURES], train['Vmp']
    X_test, y_test = test[FEATURES], test['Vmp']
    # Input and target scaling are fit only on training data.
    ann = TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(16, 8), activation='tanh', solver='lbfgs',
            max_iter=2000, random_state=42, alpha=1e-4)),
        transformer=StandardScaler())
    baseline = LinearRegression()
    ann.fit(X_train, y_train)
    baseline.fit(X_train, y_train)
    out = test.copy()
    out['ANN_Vmp'] = ann.predict(X_test)
    out['Linear_Vmp'] = baseline.predict(X_test)
    out['ANN_abs_error'] = abs(out['Vmp'] - out['ANN_Vmp'])
    scores = {'ANN': metrics(y_test, out['ANN_Vmp']),
              'Linear Regression': metrics(y_test, out['Linear_Vmp'])}
    return ann, train, out, scores


def save_artifacts(ann, train, test, scores, root=ROOT):
    for folder in ['data', 'results', 'model']:
        (root/folder).mkdir(parents=True, exist_ok=True)
    train.to_csv(root/'data'/'simulated_train.csv', index=False)
    test.to_csv(root/'results'/'test_predictions.csv', index=False)
    (root/'results'/'metrics.json').write_text(json.dumps(scores, indent=2), encoding='utf-8')
    joblib.dump(ann, root/'model'/'ann_pipeline.joblib')


if __name__ == '__main__':
    ann, train, test, scores = train_and_evaluate()
    save_artifacts(ann, train, test, scores)
    print(json.dumps(scores, indent=2))
