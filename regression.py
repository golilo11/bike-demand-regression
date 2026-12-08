"""Multiple linear ridge regression; NumPy supplies arrays, not an ML estimator."""
import csv
from datetime import date
import math
import numpy as np

FEATURES = ['气温', '湿度', '风速', '2012年', '节假日', '工作日', '年周期sin', '年周期cos'] + [f'星期{i}' for i in range(1, 7)] + ['阴雾天气', '小雨雪天气']

def load_rows(path='day.csv'):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def features(row):
    """Whitelist excludes cnt, casual, registered and record identifiers."""
    dt = date.fromisoformat(row['dteday'])
    angle = 2 * math.pi * (dt.timetuple().tm_yday - 1) / 365.25
    return [float(row[k]) for k in ['temp', 'hum', 'windspeed', 'yr', 'holiday', 'workingday']] + [math.sin(angle), math.cos(angle)] + [float(int(row['weekday']) == i) for i in range(1, 7)] + [float(int(row['weathersit']) == i) for i in [2, 3]]

def design(rows):
    return np.asarray([features(r) for r in rows], dtype=float)

def fit_scaler(x):
    mean, scale = x.mean(axis=0), x.std(axis=0)
    return mean, np.where(scale > 1e-12, scale, 1.0)

def objective(x, y, w, b, alpha):
    e = x @ w + b - y
    return float(e @ e / (2 * len(y)) + alpha * (w @ w) / 2)

def gradient(x, y, w, b, alpha):
    e = x @ w + b - y
    return x.T @ e / len(y) + alpha * w, float(e.mean())

def fit(x, y, alpha=0.01, rate=0.05, steps=4000):
    if alpha < 0 or rate <= 0 or steps < 1:
        raise ValueError('invalid training parameter')
    x, y = np.asarray(x, float), np.asarray(y, float)
    mean, scale = fit_scaler(x)
    z, target = (x - mean) / scale, y / 1000
    w, b, history = np.zeros(x.shape[1]), float(target.mean()), []
    for step in range(steps + 1):
        if step % 20 == 0 or step == steps:
            history.append([step, objective(z, target, w, b, alpha)])
        if step == steps:
            break
        dw, db = gradient(z, target, w, b, alpha)
        w, b = w - rate * dw, b - rate * db
    return dict(mean=mean.tolist(), scale=scale.tolist(), weights=w.tolist(), intercept=b, alpha=alpha, rate=rate, steps=steps, history=history)

def predict(model, x):
    z = (np.asarray(x, float) - model['mean']) / model['scale']
    # Keep raw linear predictions; no clipping during evaluation.
    return (z @ np.asarray(model['weights']) + model['intercept']) * 1000

def metrics(y, predicted):
    y, predicted = np.asarray(y, float), np.asarray(predicted, float)
    err = predicted - y
    return dict(mae=float(np.abs(err).mean()), rmse=float(np.sqrt(np.mean(err**2))), r2=float(1 - np.sum(err**2) / np.sum((y-y.mean())**2)), bias=float(err.mean()))
