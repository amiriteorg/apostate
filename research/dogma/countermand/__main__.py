# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run Countermand from either the archive or an extracted checkout."""

import sys
from pathlib import Path

folder = Path(__file__).parent
sys.path.insert(
    0, str(folder if (folder / "probe.py").is_file() else folder / "countermand")
)
import probe

probe.launch()
