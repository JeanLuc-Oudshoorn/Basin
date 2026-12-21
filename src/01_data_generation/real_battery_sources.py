"""Battery sources added on 2026-12-20 (collection `real_add_v4_batteries`).

Each module below holds the readers of one group of datasets. A reader is
`reader(public)`: it reads `public/<source>/` (on this machine a junction to
`D:\\Basin\\claude_scratch\\battery_raw\\<source>`) and yields the `Stretch`es of
`real_data_tables.py`. The records, licences and credit lines are in
docs/data_licenses/README.md and ATTRIBUTIONS.md.

    python src/01_data_generation/real_data_tables.py --name real_add_v4_batteries \
        --sources <the sources below> --max-covariates 5 --max-tables-per-source 1000
"""

from real_battery_a import READERS as GROUP_A
from real_battery_b import READERS as GROUP_B
from real_battery_c import READERS as GROUP_C
from real_battery_d import READERS as GROUP_D
from real_battery_e import READERS as GROUP_E
from real_battery_f import READERS as GROUP_F

READERS = {}
for _group in (GROUP_A, GROUP_B, GROUP_C, GROUP_D, GROUP_E, GROUP_F):
    _twice = sorted(set(READERS) & set(_group))
    if _twice:
        raise ValueError(f"Battery sources named twice: {_twice}")
    READERS.update(_group)
