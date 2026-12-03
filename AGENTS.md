# Environment

Always use the virtual environment in `.venv` for everything, like `.venv/bin/python` and `.venv/bin/pip`. Never use the system Python. When showing commands, drop the `.venv/bin/` prefix and assume the user has activated it.

Editors and type checkers use `.venv` through `[tool.pyright]` in `pyproject.toml`.

# Pipeline

Run the pipeline only through the `Makefile`. Type `make` to list the targets. Don't call `modal run` or the `labs.model.*` modules directly.

The order is `make data`, `make test`, `make run`, then `make report`. `make run` fetches its outputs to `data/runs/<run>/`. Use `make fetch RUN=<run>` only for an earlier run.

- `make test` and `make report` are local and quick. Run them freely.
- `make run` uses paid GPU time on Modal and takes hours. Ask the user before starting it.
- To work on the report, rebuild it from an existing run with `make report` or `make report RUN=<run>`. Don't start a new run for that.
- Everything in `docs/reports/` is generated. Never edit it by hand. Change the script, such as `labs/model/results.py`, then rerun its `make` target.
- New script outputs (reports, figures, tables) go in `docs/reports/`, named after the script: `results.py` writes `results.md` and `results-*.png`.
- `index.html` (the final report, served on GitHub Pages) is written by hand.
- `index.html` loads its figures from `docs/reports/`, so keep those paths and file names stable.
- Fetched runs in `data/runs/` are local copies and not tracked by git. The full runs stay on the Modal volume `labs-landmarks`.

# Shared checkout

Several agents may be working on `main` in this checkout at the same time. Only edit the files your task needs, and leave other changes alone.

Don't revert, reformat, stash or delete files you didn't change, even if they look stray or unfinished. When committing, stage only your own files by path, never `git add -A` or `git add .`.

# Code style

Write the code with human readers in mind
Write code with long term maintenance in mind

Prefer canonical and battle-tested technologies and frameworks in a tech stack

Simple is better than complex
Readability counts

Try to follow the other principles in the zen of python, below

# Naming

Prefer, if it makes sense, to name each output after the script that writes it, so `labs/data/summary.py` writes `docs/reports/summary.md`.

Prefer a single noun or verb for names of scripts, outputs and folders, like `download.py`, `split.py`, `summary.md` and `data/`.

# Docs


In reports and readme's, prefer short paragraphs of 1-2 sentences each. Start each section with a summary sentence. If section has a lot of text, then begin summary sentence with "Briefly," or "In summary,"

But ignore these preferences for all plans and other devolopment documents!

# The Zen of Python, by Tim Peters

Beautiful is better than ugly.
Explicit is better than implicit.
Simple is better than complex.
Complex is better than complicated.
Flat is better than nested.
Sparse is better than dense.
Readability counts.
Special cases aren't special enough to break the rules.
Although practicality beats purity.
Errors should never pass silently.
Unless explicitly silenced.
In the face of ambiguity, refuse the temptation to guess.
There should be one-- and preferably only one --obvious way to do it.
Although that way may not be obvious at first unless you're Dutch.
Now is better than never.
Although never is often better than *right* now.
If the implementation is hard to explain, it's a bad idea.
If the implementation is easy to explain, it may be a good idea.
Namespaces are one honking great idea -- let's do more of those!


