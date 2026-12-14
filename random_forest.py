import time

from sklearn.ensemble import RandomForestClassifier


def default_params(seed=42, n_estimators=100):
    return {"n_estimators": n_estimators, "random_state": seed, "n_jobs": -1}

def make_rf(params=None):
    return RandomForestClassifier(**(params or default_params()))

def train_rf(X_train, y_train, cols, params=None):
    model = make_rf(params)
    t0 = time.perf_counter()
    model.fit(X_train[cols], y_train)
    return model, time.perf_counter() - t0

def predict_rf(model, X, cols):
    t0 = time.perf_counter()
    pred = model.predict(X[cols])
    return pred, time.perf_counter() - t0