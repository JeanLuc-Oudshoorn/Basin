"""Where an annealing experiment starts: weights read from the main run's checkpoint.

Only the model weights are taken. The optimizer starts fresh (its float32
master weights are copied from these weights, its moment estimates are empty),
and the weight average starts as a copy of them. The main run's checkpoint is
opened read-only and never written.
"""

import sys
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/05_model_training"))
import start_weights  # noqa: E402
from start_weights import FIELDS, FORMATS, weights_digest  # noqa: E402, F401


def load_start_weights(config, model_settings):
    """(weights, description) for the start named in `config["annealing"]`.

    `model_settings` is the model configuration training is about to build, as
    a plain mapping; the checkpoint must describe the same architecture.
    """
    return start_weights.load_start_weights(
        config["annealing"]["start"],
        model_settings,
        ROOT / config["paths"]["training"],
        root=ROOT,
        setting="start.allow_unfinished=true in the recipe",
    )


@contextmanager
def starting_from(stage, weights, applied=None):
    """Within the block, `stage.train` starts at `weights` instead of a fresh model.

    train() builds the model, then calls the module's `make_optimizer`, then
    fits. The weights are loaded at that call: after initialisation, before
    the optimizer copies them into its float32 masters and before the weight
    average takes its starting copy. `applied` (a list) receives one entry per
    load, so the caller can tell that it happened.
    """
    make_optimizer = stage.make_optimizer

    def make_optimizer_at_start(model, options):
        model.load_state_dict(weights)
        if applied is not None:
            applied.append(True)
        return make_optimizer(model, options)

    stage.make_optimizer = make_optimizer_at_start
    try:
        yield
    finally:
        stage.make_optimizer = make_optimizer
