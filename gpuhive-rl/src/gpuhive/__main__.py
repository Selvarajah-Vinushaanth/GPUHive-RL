"""Allow ``python -m gpuhive`` to run the CLI directly."""

import sys
from gpuhive.cli.main import main

if __name__ == "__main__":
    sys.exit(main())

