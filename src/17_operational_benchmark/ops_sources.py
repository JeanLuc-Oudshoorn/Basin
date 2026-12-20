"""Readers of the operational sensor benchmark: one per dataset, grouped by domain.

Every reader is `reader(root, options)` and yields stage 14's `Table`s (see `nasa_sources.py` for the three
kinds: continuous, trend, waveform). `root` is the raw folder (`data/05_benchmarks/OPS`); each dataset's
download lies in its own sub-folder `root/<dataset>/`, untouched. The record each dataset comes from, its
licence and what was downloaded are in README.md.
"""

from sources_energy import READERS as ENERGY
from sources_energy import TITLES as ENERGY_TITLES
from sources_machines import READERS as MACHINES
from sources_machines import TITLES as MACHINES_TITLES
from sources_machining import READERS as MACHINING
from sources_machining import TITLES as MACHINING_TITLES

# dataset -> (record, reader); the record (a DOI or repository id) replaces stage 14's NASA number.
READERS = {**MACHINING, **MACHINES, **ENERGY}
TITLES = {**MACHINING_TITLES, **MACHINES_TITLES, **ENERGY_TITLES}
if set(READERS) != set(TITLES):
    raise ValueError("every dataset needs a title")
