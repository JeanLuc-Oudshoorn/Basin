"""Evaluate Chronos-3 tiny, Timestral-28M (cached once!), and any BasinNext checkpoint on our
brand-new 100% STRICT ZERO-SHOT prognostics validation set `data/05_benchmarks/val_add_v2` (1,646 cases, 8 unseen sources).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/15_basin_tiny"))
sys.path.insert(0, str(ROOT / "src/14_nasa_benchmark"))
sys.path.insert(0, str(ROOT / "src/05_model_training"))
sys.path.insert(0, str(ROOT / "src/09_fakebench"))

from eval_nasa import summarize_nasa  # noqa: E402
from eval_v4 import guarded_all, load_basin_next_checkpoint, predict_batch  # noqa: E402
from nasa_scoring import score_model  # noqa: E402


def eval_published_on_val_add_v2(
    cases: pd.DataFrame, cache_dir: Path, batch_size: int = 16
) -> dict[str, np.ndarray]:
    import fakebench
    from transform import load_config

    cache_dir.mkdir(parents=True, exist_ok=True)
    small_json = Path(
        "/mnt/c/Users/Stardustnuke/AppData/Local/Temp/claude/db8258c23eb28c7c/adc6cc26-268a-40e1-8350-27ffa4fd0fdf/scratchpad/small_models.json"
    )
    small_revs = json.loads(small_json.read_text()) if small_json.exists() else {}
    config = load_config(str(ROOT / "results/221m_model_epoch3/config.json"))

    counts = cases["covariates"].apply(len).to_numpy()
    lengths = cases["context_length"].to_numpy()
    values = cases["values"].to_numpy()
    cov_values = cases["covariate_values"].to_numpy()
    groups = cases.groupby([lengths, counts]).indices

    specs = {
        "chronos3_tiny": ("chronos3", "amazon/chronos-3-tiny"),
        "timestral_28m": ("timestral", "mistralai/Timestral-28M"),
    }
    out_map = {}
    for name, (build_as, repo) in specs.items():
        cache_file = cache_dir / f"val_add_v2_{name}.npz"
        if cache_file.exists():
            out_map[name] = np.load(cache_file)["quantiles"]
            continue
        t0 = time.time()
        rev = small_revs.get(repo, {}).get("revision")
        config["holdout"][build_as]["model_id"] = repo
        if rev:
            config["holdout"][build_as]["revision"] = rev
        batched = fakebench.build(build_as, config, batch_size=batch_size)
        takes = getattr(batched, "uses_covariates", False)
        out = np.full((len(cases), 9, 112), np.nan, dtype=np.float32)
        for (length, count), members in sorted(groups.items()):
            for start in range(0, len(members), batch_size):
                part = members[start : start + batch_size]
                ctxs = [np.asarray(values[i][:length], dtype=np.float32) for i in part]
                if takes and count:
                    given = np.stack(
                        [
                            np.asarray(cov_values[i], dtype=np.float32).reshape(
                                count, length
                            )
                            for i in part
                        ]
                    )
                    q = batched(ctxs, 112, past_covariates=given)
                else:
                    q = batched(ctxs, 112)
                out[part] = np.asarray(q, dtype=np.float32)
        np.savez(cache_file, quantiles=out, case=cases["case"].to_numpy())
        print(
            f"Cached val_add_v2 predictions for {name} in {time.time() - t0:.1f}s",
            flush=True,
        )
        out_map[name] = out
        del batched
        torch.cuda.empty_cache()
    return out_map


def eval_ckpt_on_val_add_v2(
    ckpt_path: str,
    cases: pd.DataFrame,
    contexts: list,
    device: torch.device,
    batch_size: int = 24,
    mode: str = "sym",
):
    model, _ = load_basin_next_checkpoint(ckpt_path, device)
    counts = cases["covariates"].apply(len).to_numpy()
    lengths = cases["context_length"].to_numpy()
    values = cases["values"].to_numpy()
    cov_values = cases["covariate_values"].to_numpy()
    groups = cases.groupby([lengths, counts]).indices
    preds = np.full((len(cases), 9, 112), np.nan, dtype=np.float32)
    for (length, count), members in sorted(groups.items()):
        for start in range(0, len(members), batch_size):
            part = members[start : start + batch_size]
            ctx_b = np.stack(
                [np.asarray(values[i][:length], dtype=np.float32) for i in part]
            )[:, None, :]
            cov_b = (
                np.stack(
                    [
                        np.asarray(cov_values[i], dtype=np.float32).reshape(
                            count, length
                        )
                        for i in part
                    ]
                )
                if (count > 0 and mode != "nocov")
                else None
            )
            preds[part] = predict_batch(
                model, ctx_b, cov_b, device, mirror=(mode == "sym"), trend_diff=False
            )
    del model
    torch.cuda.empty_cache()
    return guarded_all(preds, contexts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="*")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--include-published", action="store_true")
    ap.add_argument("--also-nocov", action="store_true")
    args = ap.parse_args()

    cases = pd.read_parquet(ROOT / "data/05_benchmarks/val_add_v2/cases.parquet")
    values = cases["values"].to_numpy()
    lengths = cases["context_length"].to_numpy()
    contexts = [np.asarray(v, dtype=np.float32)[:n] for v, n in zip(values, lengths)]
    zero = np.zeros(len(cases))
    last = np.array([c[-1] for c in contexts])
    naive_df = score_model(
        cases, np.repeat(np.repeat(last[:, None, None], 9, axis=1), 112, axis=2), zero
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}
    if args.include_published:
        pub = eval_published_on_val_add_v2(
            cases, ROOT / "results/basin_next/val_add_v2_cache", batch_size=16
        )
        for k, q in pub.items():
            results[k] = summarize_nasa(cases, q, naive_df)

    for ckpt in args.checkpoints:
        tag = Path(ckpt).parent.name + "_" + Path(ckpt).stem
        q = eval_ckpt_on_val_add_v2(
            ckpt, cases, contexts, device, batch_size=args.batch, mode="sym"
        )
        results[tag] = summarize_nasa(cases, q, naive_df)
        if args.also_nocov:
            q_nc = eval_ckpt_on_val_add_v2(
                ckpt, cases, contexts, device, batch_size=args.batch, mode="nocov"
            )
            results[tag + "_nocov"] = summarize_nasa(cases, q_nc, naive_df)

    print(
        f"\n=== STRICT ZERO-SHOT VAL_ADD_V2 ({len(cases)} cases, 8 UNSEEN real_add_v2 sources) ==="
    )
    ov = {
        k: {"nMASE": v["nMASE"], "nCRPS": v["nCRPS"], "median_case": v["median_case"]}
        for k, v in results.items()
    }
    print(pd.DataFrame(ov).T.round(4).to_string())
    print("\n=== PER-SOURCE nMASE ===")
    print(
        pd.DataFrame({k: v["per_dataset_nMASE"] for k, v in results.items()})
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
