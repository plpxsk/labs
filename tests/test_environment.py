import sys
import unittest
from pathlib import Path

from labs import config


class EnvironmentTests(unittest.TestCase):
    def test_runs_in_project_venv(self):
        """Run the tests with .venv/bin/python (or `make test`), never the system Python."""
        self.assertEqual(Path(sys.prefix).resolve(), (config.ROOT / ".venv").resolve(),
                         f"Tests ran under {sys.executable}; use .venv/bin/python -m unittest discover -s tests")
