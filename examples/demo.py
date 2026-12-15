"""Run the bundled demo: python examples/demo.py (from the repo root)."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from vaegen.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["demo"]))
