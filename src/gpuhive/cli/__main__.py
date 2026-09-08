"""Allow ``python -m gpuhive.cli``."""

import sys

from gpuhive.cli.main import main

if __name__ == "__main__":
    sys.exit(main())
