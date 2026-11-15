"""Location of externally stored steering experiment inputs and outputs."""

import os
from pathlib import Path

RUN_ROOT = Path(os.environ.get("ZEITGEIST_STEERING_ROOT", "steering-runs")).resolve()
