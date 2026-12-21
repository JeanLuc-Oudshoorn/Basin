"""Cyber-physical sources added on 2026-12-20 (collection `real_add_v5_cps`).

Each module below holds the readers of one topic: capacitors and power electronics (a), engines (b),
composite-material fatigue (c), machining (d), bearings and gears (e). A reader is `reader(public)`: it reads
`public/<source>/` (on this machine a junction to `D:\\Basin\\claude_scratch\\cps_raw\\<source>`) and yields the
`Stretch`es of `real_data_tables.py`. The records, licences and credit lines are in
docs/data_licenses/README.md and ATTRIBUTIONS.md.

    python src/01_data_generation/real_data_tables.py --name real_add_v5_cps \
        --sources <the sources below> --max-covariates 5 --max-tables-per-source 1000
"""

from real_cps_a import READERS as CAPACITORS
from real_cps_b import READERS as ENGINES
from real_cps_c import READERS as COMPOSITES
from real_cps_d import READERS as MACHINING
from real_cps_e import READERS as BEARINGS

READERS = {}
for _group in (CAPACITORS, ENGINES, COMPOSITES, MACHINING, BEARINGS):
    _twice = sorted(set(READERS) & set(_group))
    if _twice:
        raise ValueError(f"Sources named twice: {_twice}")
    READERS.update(_group)
