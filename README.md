# Landmark prediction in multiple myeloma

Report: https://plpxsk.github.io/labs/

This project predicts death within two years from routine labs and basic clinical data, using the open MMRF CoMMpass cohort. It compares four classical models and two transformers at 30, 180, 360 and 540 days after first treatment.

## Results

For the final report, [Report](index.html) 

  * This report is generated manually, based on the following.

The final report uses info from the pipeline outputs:

| Artifact | What it is |
|---|---|
| [Results](docs/reports/results.md) | Generated tables and figures for every model and landmark |
| [Lab masking](docs/reports/interpret.md) | Interpretaion: which labs each model relies on |
| [Data summary](docs/reports/summary.md) | Train vs holdout split, labs, visits and outcomes |
| [Analysis plan](docs/plans/analysis.md) | Design choices |
| [Limitations](docs/limitations.md) | Known weaknesses and next steps |

Files in `docs/reports/` are generated; don't edit them by hand. The holdout summary, `docs/reports/summary-holdout.md`, stays closed until final evaluation.

## Run

Everything runs through `make`; type `make` to list the targets. First activate `.venv`, install the project with its `remote` extra, and configure a Modal profile.

```sh
make data
make test
make smoke
make run
make report
```

| Step | What it does | Output |
|---|---|---|
| `make data` | Downloads the open extract, builds input tables on the fixed split and summarizes them | `data/`, `docs/reports/summary*.md` |
| `make test` | Runs the unit tests locally in seconds | — |
| `make smoke` | Fits and scores every model on one fold and seed on Modal, to check the setup | Modal volume only |
| `make run` | Fits and scores every model on Modal, then fetches the outputs | `data/runs/<run>/` |
| `make report` | Builds the generated reports from the newest run, or `RUN=<run>` | `docs/reports/` |

`make smoke` and `make run` use paid GPU time, and a full run takes hours. To change only the reports, rerun `make report` on an existing run.

Fetch an earlier run with `make fetch RUN=<run>`; its `run.json` records the commit and settings. Clean up with `make clean-report`, `make clean-runs` or `make clean`. Full runs, including models, stay on the Modal volume `labs-landmarks`.

## Muse

Install the Muse dependencies with `pip install -e '.[muse]'` and fill in `.env.muse` ([example](.env.muse.example)). Run `make muse-data` once from the local holdout tables, then run `make muse` to check the snapshot and send it to Muse. With a local model run, `make muse` reports weighted AUC and Muse feature importance, and `make muse-report MUSE_RUN=<id>` rebuilds the report for a saved Muse run.

## Layout

| Path | Contents |
|---|---|
| `labs/data/` | Download, split, build and summarize the CoMMpass tables |
| `labs/model/` | Features, models, Modal jobs, evaluation and report scripts |
| `labs/config.py` | Paths, landmarks and every model setting |
| `tests/` | Unit tests |
| `data/` | Local data and fetched runs, not tracked except `split.json` |
| `docs/` | Report, plan, limitations and generated reports |
