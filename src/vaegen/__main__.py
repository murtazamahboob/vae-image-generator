"""Allow ``python -m vaegen demo`` / ``python -m vaegen benchmark``."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
