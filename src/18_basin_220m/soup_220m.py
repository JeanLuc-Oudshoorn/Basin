"""WiSE-FT / SWA Weight-Space Model Soup Evaluator for Basin-215M on val_add_v5."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
for sub in (
    "src/18_basin_220m",
    "src/15_basin_tiny",
    "src/14_nasa_benchmark",
    "src/05_model_training",
):
    sys.path.insert(0, str(ROOT / sub))

from model_220m import Basin220M, Basin220MConfig  # noqa: E402
from nasa_scoring import score_model  # noqa: E402
from train_220m import eval_val4_fast  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cool-dir",
        required=True,
        help="Run directory containing ema_step_*.pt / best_val4.pt / best_grpB.pt / pre_decay.pt",
    )
    ap.add_argument(
        "--plat-dir", default="", help="Optional separate plateau directory"
    )
    ap.add_argument("--val5-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--backup-dir", default="")
    ap.add_argument("--tag", default="v4_bidir")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    v5_dir = Path(args.val5_dir)
    cases = pd.read_parquet(v5_dir / "cases.parquet")
    sources = json.loads((v5_dir / "sources.json").read_text(encoding="utf-8"))
    contexts = [
        np.asarray(v, dtype=np.float32)[:n]
        for v, n in zip(cases["values"], cases["context_length"])
    ]
    last = np.array([c[-1] for c in contexts])
    naive = score_model(
        cases,
        np.repeat(np.repeat(last[:, None, None], 9, axis=1), 112, axis=2),
        np.zeros(len(cases)),
    )

    base_cool = Path(args.cool_dir)
    base_plat = Path(args.plat_dir) if args.plat_dir else base_cool
    snaps = sorted(base_cool.glob("ema_step_*.pt"))
    paths: dict[str, Path] = {}
    if len(snaps) >= 4:
        for i, p in enumerate(snaps[-4:]):
            paths[f"S{i + 1}"] = p
    else:
        for i, p in enumerate(snaps):
            paths[f"S{i + 1}"] = p
    if (base_cool / "best_val4.pt").exists():
        paths["BV"] = base_cool / "best_val4.pt"
    if (base_cool / "best_grpB.pt").exists():
        paths["BB"] = base_cool / "best_grpB.pt"
    if (base_plat / "pre_decay.pt").exists():
        paths["PD"] = base_plat / "pre_decay.pt"
    elif (base_plat / "best_val4.pt").exists() and base_plat != base_cool:
        paths["PD"] = base_plat / "best_val4.pt"
    if not paths:
        raise FileNotFoundError(f"No checkpoints found in {base_cool}")

    print(
        f"Loading {len(paths)} EMA checkpoints to CPU RAM: { {k: p.name for k, p in paths.items()} }",
        flush=True,
    )
    ckpts = {
        k: torch.load(p, map_location="cpu", weights_only=False)  # nosec B614
        for k, p in paths.items()
    }
    sds = {k: ckpts[k].get("ema_state_dict") or ckpts[k]["state_dict"] for k in paths}

    anchor_k = "BV" if "BV" in ckpts else next(iter(ckpts))
    cfg_dict = ckpts[anchor_k]["config"]
    valid_fields = set(Basin220MConfig.__dataclass_fields__.keys())
    cfg = Basin220MConfig(**{k: v for k, v in cfg_dict.items() if k in valid_fields})
    model = Basin220M(cfg, grad_checkpoint=False).to(device)
    model.eval()

    snap_ks = [k for k in ("S1", "S2", "S3", "S4") if k in sds]
    recipes: list[tuple[str, dict[str, float]]] = []
    if "BV" in sds:
        recipes.append(("best_val_solo", {"BV": 1.0}))
    if "BB" in sds:
        recipes.append(("best_grpB_solo", {"BB": 1.0}))
    if snap_ks:
        recipes.append((f"final_{snap_ks[-1]}_solo", {snap_ks[-1]: 1.0}))
    if len(snap_ks) >= 2:
        recipes.append(("SWA_last2", {snap_ks[-1]: 0.60, snap_ks[-2]: 0.40}))
    if len(snap_ks) >= 3:
        recipes.append(
            ("SWA_last3", {snap_ks[-1]: 0.50, snap_ks[-2]: 0.25, snap_ks[-3]: 0.25})
        )
    if len(snap_ks) >= 4:
        recipes.append(
            (
                "SWA_last4",
                {
                    snap_ks[-1]: 0.40,
                    snap_ks[-2]: 0.25,
                    snap_ks[-3]: 0.20,
                    snap_ks[-4]: 0.15,
                },
            )
        )
    if "BV" in sds and "BB" in sds:
        recipes.append(("WiSE_BV_BB_60_40", {"BV": 0.60, "BB": 0.40}))
        recipes.append(("WiSE_BV_BB_40_60", {"BV": 0.40, "BB": 0.60}))
    if "BV" in sds and "PD" in sds:
        recipes.append(("WiSE_BV_PD_80_20", {"BV": 0.80, "PD": 0.20}))
    if "BV" in sds and "BB" in sds and "PD" in sds:
        recipes.append(("WiSE_BV_BB_PD", {"BV": 0.45, "BB": 0.35, "PD": 0.20}))

    results = []
    best_comp = 1e9
    best_name = None
    best_sd = None
    best_rep = None

    for name, weights in recipes:
        t0 = time.perf_counter()
        keys = list(sds[anchor_k].keys())
        blended = {}
        for k in keys:
            acc = None
            for src, w in weights.items():
                t = sds[src][k].float()
                acc = t * w if acc is None else acc + t * w
            blended[k] = acc.to(sds[anchor_k][k].dtype)
        model.load_state_dict(blended, strict=True)
        r_f, r_b = eval_val4_fast(
            model, cases, contexts, naive, sources, device, use_bf16=False
        )
        pm = r_f["per_dataset_nMASE"]
        # Balanced Pareto objective: rewards BOTH all15 (Group A+B) AND Group B(7) equally strongly
        comp = float(
            np.exp(
                0.45 * np.log(r_f["nMASE_all14"]) + 0.55 * np.log(r_f["nMASE_groupB"])
            )
        )
        print(
            f"[{name:20s}] comp={comp:.4f} | all15={r_f['nMASE_all14']:.4f}(v4={r_f['nMASE_all14_v4']:.4f}) w15={r_f['nMASE_w']:.4f} "
            f"A={r_f['nMASE_groupA']:.4f} B7={r_f['nMASE_groupB']:.4f}(B6={r_f['nMASE_groupB6']:.4f} alfa={r_f['nMASE_alfa']:.4f}) "
            f"nCRPS={r_f['nCRPS']:.4f} | BASE B7={r_b['nMASE_groupB']:.4f} "
            f"| vtol={pm['cmu_vtol']:.4f} vo={pm['kios_m300_vo']:.4f} surge={pm['surge_transistors']:.4f} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        results.append(
            {
                "name": name,
                "weights": weights,
                "composite": comp,
                "fused": r_f,
                "base": r_b,
            }
        )
        if comp < best_comp:
            best_comp = comp
            best_name = name
            best_sd = blended
            best_rep = {
                "val4_fused": r_f,
                "val4_base": r_b,
                "soup_name": name,
                "soup_weights": weights,
                "composite": comp,
            }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "wise_soup.pt"
    payload = {
        "model_version": f"basin_215m_{args.tag}_{best_name}",
        "config": cfg_dict,
        "step": ckpts[anchor_k].get("step", 0),
        "origins_seen": ckpts[anchor_k].get("origins_seen", 0),
        "ema_state_dict": best_sd,
        "eval_report": best_rep,
    }
    torch.save(payload, out_p)
    (out_dir / "soup_sweep.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    if args.backup_dir:
        bdir = Path(args.backup_dir)
        bdir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out_p, bdir / "wise_soup.pt")
        shutil.copyfile(out_dir / "soup_sweep.json", bdir / "soup_sweep.json")
    print(f"\nBEST SOUP = {best_name} (comp={best_comp:.4f}) -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
