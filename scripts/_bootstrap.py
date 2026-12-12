"""Put the src/ folder on the import path so scripts can import the package.

The repo path contains a space, so we build the path from __file__ instead of
relying on the shell.
"""

import pathlib
import sys

SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
