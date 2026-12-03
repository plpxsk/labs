"""Nested ridge selection uses explicit inner splits to refit censoring and preprocessing."""
import os

import numpy as np
from sklearn.utils.parallel import Parallel, delayed
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold

from labs import config
from labs.model.pipeline import build, columns, grid
from labs.model.weights import weights


def fit(train, name, params):
    w = weights(train, train)
    model = build(name, params)
    key = model.steps[-1][0] + "__sample_weight"
    known = train.filter(w > 0)
    model.fit(known.select(columns(name)).to_numpy(), known["label"].to_numpy(),
              **{key: w[w > 0]})
    return model


def predict(model, target, name):
    return model.predict_proba(target.select(columns(name)).to_numpy())[:, 1]


def select(train, name):
    choices = grid(name)
    if len(choices) == 1:
        return choices[0]
    splitter = StratifiedGroupKFold(config.INNER_FOLDS, shuffle=True, random_state=0)
    losses = np.zeros(len(choices))
    for a, b in splitter.split(np.arange(len(train)), train["label"].fill_null(-1), groups=train["patient_id"]):
        training, validation = train[a], train[b]
        w = weights(training, validation)
        known = validation.filter(w > 0)
        def loss(params):
            model = fit(training, name, params)
            return log_loss(known["label"], predict(model, known, name),
                            sample_weight=w[w > 0], normalize=False, labels=[0, 1])
        jobs = min(len(choices), int(os.getenv("LABS_N_JOBS", "1")))
        losses += Parallel(n_jobs=jobs, prefer="threads")(delayed(loss)(params) for params in choices)
    return choices[np.argmin(losses)]
