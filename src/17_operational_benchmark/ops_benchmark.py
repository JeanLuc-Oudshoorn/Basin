"""Stage 17: the operational sensor benchmark, built exactly like the NASA benchmark (stage 14).

Public recordings of machines and energy systems (machining, motors, pumps, turbines, gearboxes, batteries,
electric vehicles, a building) that Basin was never trained or validated on, all under CC BY 4.0 or CC0.
The stage reuses stage 14's code unchanged: the same table format (`nasa_tables.py`), the same conversion
loop (`convert_nasa.convert_dataset`), the same case drawing (`nasa_cases.py`: windows that do not overlap,
contexts of 128 to 2,048 points in turn, 64 for short tables, a target that moves, up to five other moving
sensors as past covariates, at most 400 cases per dataset shared fairly between units and kinds) and the
same scores. Only the readers differ (`ops_sources.py`).

    python src/17_operational_benchmark/convert_ops.py   # downloads -> tables (CPU)
    python src/17_operational_benchmark/ops_cases.py     # tables -> cases (CPU)

The raw downloads lie in `data/05_benchmarks/OPS/<dataset>/` (on this machine a junction to
D:/Basin/ops_raw), the tables and cases in `data/05_benchmarks/OPS_processed/`.
"""

# ruff: noqa: E402

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "14_nasa_benchmark"))

from nasa_tables import DEFAULTS as NASA_DEFAULTS
from nasa_tables import Benchmark
from ops_sources import READERS, TITLES

SECTION = "operational_benchmark"
DEFAULTS = {
    **NASA_DEFAULTS,
    "raw": "data/05_benchmarks/OPS",
    "processed": "data/05_benchmarks/OPS_processed",
    "results": "results/model/operational_benchmark",
    "datasets": list(READERS),
    # Readers' own options; every reader states what it keeps and why.
    "conversion": {"seed": 17},
}

OPERATIONAL = Benchmark(
    section=SECTION,
    name="Operational sensor benchmark",
    about="public recordings of machines and energy systems (CC BY 4.0 or CC0)",
    stage="17_operational_benchmark",
    defaults=DEFAULTS,
    readers=READERS,
    titles=TITLES,
    source="public research data repositories (Zenodo, figshare, Mendeley Data, SND, "
    "university repositories); see src/17_operational_benchmark/README.md",
    convert_script="convert_ops.py",
    cases_script="ops_cases.py",
)
