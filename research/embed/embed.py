# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compatibility entry point for the original Embed release."""

from concordance import Concordance as Embed
from concordance import cutoff, decide, main, project

__all__ = ["Embed", "cutoff", "decide", "project"]

if __name__ == "__main__":
    main()
