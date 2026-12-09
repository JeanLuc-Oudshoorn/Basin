"""Weights between those of two training runs of the same model. (CPU)

    python src/10_annealing/average_weights.py \
        --first results/model/annealing/process_curves_lr5e-5/training \
        --second results/model/annealing/process_cycles_lr5e-5/training \
        --share 0.3 \
        --output results/model/annealing/curves_cycles_030/training

Every weight becomes (1 - share) * first + share * second, of the selected
(best validated) weights of both runs. An annealing run that learned something
new and lost something else on the way can be taken back part of the way like
this: when the second run started from the first one, the weights between them
often keep most of what was gained and little of what was lost.

The output folder gets what a training folder has for the stages after it:

    model.pt               the averaged weights, for forecasting and benchmarks
    latest_checkpoint.pt   the same weights as a start for another run
                           (`start.checkpoint` of a recipe); it holds no
                           optimizer state, so a run cannot be resumed from it
    averaged_weights.json  what was averaged
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/05_model_training"))

from start_weights import FIELDS, FORMATS, weights_digest  # noqa: E402

MODEL, CHECKPOINT, RECORD = "model.pt", "latest_checkpoint.pt", "averaged_weights.json"
STOP_REASON = "averaged_weights"


def average(first, second, share):
    """(1 - share) * first + share * second for every floating tensor.

    Counters and other whole-number tensors are taken from `second`. The two
    must hold the same tensors: the same names, shapes and number types.
    """
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"share must lie between 0 and 1, not {share}")
    if set(first) != set(second):
        different = sorted(set(first) ^ set(second))
        raise ValueError(
            f"The two runs hold different tensors, for example {different[:3]}"
        )
    mixed = {}
    for name, value in second.items():
        other = first[name]
        if other.shape != value.shape or other.dtype != value.dtype:
            raise ValueError(
                f"Tensor {name} differs between the runs: "
                f"{tuple(other.shape)} {other.dtype} and {tuple(value.shape)} {value.dtype}"
            )
        if value.is_floating_point():
            # In double precision, so that the rounding to the stored type
            # (bfloat16 for most weights) happens once, at the end.
            blend = (1.0 - share) * other.double() + share * value.double()
            mixed[name] = blend.to(value.dtype)
        else:
            mixed[name] = value.clone()
    return mixed


def _checkpoint(directory):
    path = Path(directory) / CHECKPOINT
    if not path.is_file():
        raise FileNotFoundError(f"No {CHECKPOINT} in {directory}")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if state.get("format") not in FORMATS:
        raise ValueError(f"{path} is not a training checkpoint")
    if state.get("stop_reason") is None:
        raise ValueError(f"{path} was written while its run was still going")
    return state


def _shown(path):
    """A path as the record shows it: from the project folder where it lies in it."""
    path = path.resolve()
    return (path.relative_to(ROOT) if path.is_relative_to(ROOT) else path).as_posix()


def write(first, second, share, output):
    """Average the selected weights of two training folders into `output`."""
    first, second, output = Path(first), Path(second), Path(output)
    if output.resolve() in (first.resolve(), second.resolve()):
        raise ValueError("The output folder must not be one of the two runs")
    if (output / MODEL).exists() or (output / CHECKPOINT).exists():
        raise FileExistsError(f"{output} already holds weights")
    one, two = _checkpoint(first), _checkpoint(second)
    if one["identity"]["model"] != two["identity"]["model"]:
        raise ValueError("The two runs trained different models")
    field = FIELDS["best"]
    weights = average(one[field], two[field], share)
    record = {
        "first": _shown(first),
        "second": _shown(second),
        "share_of_second": share,
        "first_weights_sha256": weights_digest(one[field]),
        "second_weights_sha256": weights_digest(two[field]),
        "weights_sha256": weights_digest(weights),
        "first_step": one["best_step"],
        "second_step": two["best_step"],
    }
    output.mkdir(parents=True, exist_ok=True)
    # The second run's model file with other weights: the stages that forecast
    # read the model and its pipeline from it, and those are the same.
    model = torch.load(second / MODEL, map_location="cpu", weights_only=True)
    if set(model["state_dict"]) != set(weights):
        raise ValueError(f"{second / MODEL} holds other tensors than its checkpoint")
    model["state_dict"] = weights
    torch.save(model, output / MODEL)
    torch.save(
        {
            "format": two["format"],
            "identity": two["identity"],
            "state_dict": weights,
            "best_state_dict": weights,
            "epoch": two["epoch"],
            "step": two["step"],
            "best_step": two["best_step"],
            "stop_reason": STOP_REASON,
            "averaged_from": record,
        },
        output / CHECKPOINT,
    )
    with (output / MODEL).open("rb") as stream:
        record["model_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    (output / RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--first", required=True, help="training folder of one run")
    parser.add_argument("--second", required=True, help="training folder of the other")
    parser.add_argument(
        "--share", type=float, required=True, help="weight of the second run, 0 to 1"
    )
    parser.add_argument("--output", required=True, help="folder for the result")
    args = parser.parse_args()
    paths = [
        path if path.is_absolute() else ROOT / path
        for path in map(Path, (args.first, args.second, args.output))
    ]
    record = write(paths[0], paths[1], args.share, paths[2])
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
