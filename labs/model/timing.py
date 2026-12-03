"""Log how long each pipeline stage takes, so Modal logs show where a run spends its time."""
from contextlib import contextmanager
from time import perf_counter


@contextmanager
def timed(label):
    start = perf_counter()
    yield
    print(f"[time] {label}: {perf_counter() - start:.1f}s", flush=True)
