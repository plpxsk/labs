"""Landmark-specific Kaplan–Meier estimates and censoring weights."""
import numpy as np
from labs.config import HORIZON_DAYS


def survival(train, reverse=False):
    time, event = train["time"].to_numpy(), train["event"].to_numpy()
    times, index, counts = np.unique(time, return_inverse=True, return_counts=True)
    risk = len(time) - np.r_[0, counts.cumsum()[:-1]]
    deaths = np.bincount(index[event], minlength=len(times))
    failures = counts - deaths if reverse else deaths
    if reverse:
        risk -= deaths
    hazards = np.divide(failures, risk, out=np.zeros(len(times)), where=risk > 0)
    values = np.r_[1., np.cumprod(1 - hazards)]
    def estimate(t, side="right"):
        return values[np.searchsorted(times, t, side=side)]
    return estimate


def weights(train, target):
    result = np.zeros(len(target))
    for day in target["landmark"].unique():
        mask = target["landmark"].to_numpy() == day
        sample = train.filter(train["landmark"] == day)
        if not len(sample):
            result[mask] = np.nan
            continue
        g = survival(sample, reverse=True)
        if sample["time"].max() < HORIZON_DAYS or g(HORIZON_DAYS) <= 0:
            result[mask] = np.nan
            continue
        deaths = mask & (target["label"].to_numpy() == 1)
        result[deaths] = 1 / g(target["time"].to_numpy()[deaths], "left")
        result[mask & (target["label"].to_numpy() == 0)] = 1 / g(HORIZON_DAYS)
    return result
