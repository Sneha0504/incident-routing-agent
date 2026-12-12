"""Step 1: build one-row-per-incident tables and the time split."""

import _bootstrap  # noqa: F401
from incident_routing import prepare

if __name__ == "__main__":
    prepare.run()
