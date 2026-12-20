"""Turn the downloads of the operational sensor benchmark into standard tables (CPU).

Stage 14's conversion loop with this stage's readers (see ops_benchmark.py):

    python src/17_operational_benchmark/convert_ops.py
    python src/17_operational_benchmark/convert_ops.py --datasets cira_pumps ebike_pack
"""

# ruff: noqa: E402

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "14_nasa_benchmark")]
from convert_nasa import main
from ops_benchmark import OPERATIONAL

if __name__ == "__main__":
    main(benchmark=OPERATIONAL, description=__doc__)
