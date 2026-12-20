"""Cut the tables of the operational sensor benchmark into cases (CPU).

Stage 14's case drawing, unchanged, with this stage's settings (see ops_benchmark.py). Writes
`data/05_benchmarks/OPS_processed/cases.parquet` and `prepared.json`.

    python src/17_operational_benchmark/ops_cases.py
"""

# ruff: noqa: E402

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "14_nasa_benchmark")]
from nasa_cases import main
from ops_benchmark import OPERATIONAL

if __name__ == "__main__":
    main(benchmark=OPERATIONAL, description=__doc__)
