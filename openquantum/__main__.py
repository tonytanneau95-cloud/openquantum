"""Entry point for `python3 -m openquantum`."""

from __future__ import annotations

import sys

from openquantum.cli import main

if __name__ == "__main__":
    sys.exit(main())
