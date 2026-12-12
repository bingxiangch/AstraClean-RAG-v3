#!/usr/bin/env python3
"""Run experiments/simple_scripts/split.py from the repository root.

    python split.py ./testdata/AddressTable/slice_us_dirty_100.csv \\
                    ./testdata/AddressTable/slice_us_clean_100.csv
"""

import runpy
from pathlib import Path

TARGET = Path(__file__).resolve().parent / "experiments" / "simple_scripts" / "split.py"
runpy.run_path(str(TARGET), run_name="__main__")
