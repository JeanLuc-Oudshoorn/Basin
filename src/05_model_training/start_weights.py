"""Start a training run at the weights of an earlier run's checkpoint.

    "training": {"start_from": {"checkpoint": "results/model/training/latest_checkpoint.pt",
                                "weights": "best"}}

Only the model weights are taken. The data may be entirely new: nothing of
the earlier run's tables, split, schedule or position is used. The optimizer
starts fresh (its float32 master weights are copied from these weights, its
moment estimates are empty), the learning-rate schedule starts at its first
update, and the weight average starts as a copy of the weights. The earlier
checkpoint is opened read-only and never written.

The model has to be the same: every model setting the checkpoint records must
equal the configuration's. The annealing stage starts its experiments the
same way (src/10_annealing/annealing_start.py).
"""

import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
FORMATS = ("rwkv_epoch_checkpoint_v1", "rwkv_timed_checkpoint_v1")
FIELDS = {"best": "best_state_dict", "last": "state_dict"}
OPTIONS = {"checkpoint", "weights", "allow_unfinished"}
RECORD = "start_weights.json"


def weights_digest(weights):
    """Same fingerprint as the holdout stage's `evaluated_weights_sha256`."""
    digest = hashlib.sha256()
    for name, tensor in sorted(weights.items()):
        header = json.dumps(
            [name, str(tensor.dtype), list(tensor.shape)], separators=(",", ":")
        ).encode()
        digest.update(len(header).to_bytes(8, "little"))
        digest.update(header)
        raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        digest.update(memoryview(raw))
    return digest.hexdigest()


def _plain(value):
    """Tuples and lists compare equal after a round trip through JSON."""
    return json.loads(json.dumps(value, sort_keys=True))


def start_options(training):
    """The checked `training.start_from` setting, or None when there is none."""
    start = training.get("start_from")
    if start is None:
        return None
    if not isinstance(start, dict) or not isinstance(start.get("checkpoint"), str):
        raise ValueError(
            "training.start_from must be null or an object with the path of a "
            "training checkpoint, e.g. "
            '{"checkpoint": "results/model/training/latest_checkpoint.pt"}'
        )
    unknown = sorted(set(start) - OPTIONS)
    if unknown:
        raise ValueError(f"Unknown training.start_from fields: {unknown}")
    if start.get("weights", "best") not in FIELDS:
        raise ValueError("training.start_from.weights must be 'best' or 'last'")
    if not isinstance(start.get("allow_unfinished", False), bool):
        raise ValueError("training.start_from.allow_unfinished must be true or false")
    return {
        "checkpoint": start["checkpoint"],
        "weights": start.get("weights", "best"),
        "allow_unfinished": start.get("allow_unfinished", False),
    }


def load_start_weights(
    start,
    model_settings,
    training_directory,
    *,
    root=ROOT,
    setting="training.start_from.allow_unfinished=true",
):
    """(weights, description) of the start `start` names.

    `model_settings` is the model configuration training is about to build, as
    a plain mapping; the checkpoint must describe the same architecture.
    `training_directory` is where the new run writes: a run cannot start from
    a checkpoint in its own folder, which it is about to replace.
    """
    path = Path(start["checkpoint"])
    path = path if path.is_absolute() else Path(root) / path
    if not path.is_file():
        raise FileNotFoundError(f"The start checkpoint was not found: {path}")
    if path.resolve().parent == Path(training_directory).resolve():
        raise ValueError(
            f"A run cannot start from a checkpoint in its own training folder "
            f"({path.parent}): it would overwrite it. Give the new run another "
            "paths.training, or move the earlier run's folder."
        )
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if state.get("format") not in FORMATS:
        raise ValueError(
            f"{path} is not a training checkpoint; a run starts from "
            "latest_checkpoint.pt of a training run"
        )
    saved = _plain(state["identity"]["model"])
    wanted = _plain(model_settings)
    different = sorted(
        key for key in wanted if key in saved and saved[key] != wanted[key]
    )
    if different:
        raise ValueError(
            f"Start checkpoint {path} holds another model than the configuration "
            f"describes; differing settings: {different}"
        )
    reason = state.get("stop_reason")
    if reason is None and not start.get("allow_unfinished", False):
        raise ValueError(
            f"{path} was written while its training run was still going, after "
            f"{state['step']:,} optimizer steps, so it is not the final checkpoint. "
            f"Wait for the run to finish, or use {setting} to start from "
            "intermediate weights."
        )
    field = FIELDS[start["weights"]]
    # Copies in memory, so the checkpoint file is released again right away
    # instead of staying mapped for the whole run.
    weights = {name: tensor.clone() for name, tensor in state[field].items()}
    description = {
        "checkpoint": start["checkpoint"],
        "weights": start["weights"],
        "field": field,
        # The update the weights are from: the selected (best validated) one,
        # or the last one of the run.
        "step": state["best_step"] if start["weights"] == "best" else state["step"],
        "checkpoint_step": state["step"],
        "checkpoint_epoch": state["epoch"],
        "checkpoint_stop_reason": reason,
        "weights_sha256": weights_digest(weights),
        "tensors": len(weights),
        "parameters": sum(tensor.numel() for tensor in weights.values()),
    }
    del state
    return weights, description
