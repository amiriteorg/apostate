# SPDX-License-Identifier: AGPL-3.0-or-later
"""Launch the same commands from the kit, its extracted root or the checkout."""

import sys
from pathlib import Path

root = Path(__file__).parent
if (root / "runner.py").is_file():
    sys.path.insert(0, str(root))
else:
    sys.path.insert(0, str(root / "mandate"))

import runner

runner.main()
