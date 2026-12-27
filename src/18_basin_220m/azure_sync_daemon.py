"""Sidecar Azure Blob Storage sync daemon for Basin-215M RunPod training.

Watches a local NVMe training run directory (e.g., `/tmp/basin215m/runs/basin_215m_v1`)
and periodically pushes updated checkpoints (`best_val4.pt`, `pre_decay.pt`, `latest.pt`)
and `train.jsonl` to Azure Blob Storage using `AzureCheckpointStore` (per-block MD5 +
atomic block-list commit + readback MD5/SHA-256 verification).

Credentials (`AZURE_ENDPOINT`, `AZURE_STORAGE_KEY`) are loaded from environment variables
or from `<root>/.env` without ever printing secret values.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/05_model_training"))

from checkpoint_upload import AzureCheckpointStore  # noqa: E402

CHECKPOINT_FILES = (
    "best_val4.pt",
    "best_grpB.pt",
    "wise_soup.pt",
    "best_head.pt",
    "pre_decay.pt",
    "latest.pt",
)
LOG_FILES = ("train.jsonl", "soup_sweep.json")


def _sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
        return (st.st_size, st.st_mtime_ns)
    except FileNotFoundError:
        return None


def _is_stable(path: Path, wait_s: float = 5.0) -> tuple[int, int] | None:
    s1 = _sig(path)
    if s1 is None or s1[0] == 0:
        return None
    time.sleep(wait_s)
    s2 = _sig(path)
    return s2 if s1 == s2 else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--watch-dir",
        required=True,
        help="Local run dir containing latest.pt / best_val4.pt / train.jsonl",
    )
    ap.add_argument(
        "--prefix",
        required=True,
        help="Azure blob prefix, e.g. results/basin_215m/basin_215m_v1",
    )
    ap.add_argument("--container", default="checkpoints")
    ap.add_argument(
        "--root",
        default=str(ROOT),
        help="Directory containing .env (if creds not in env)",
    )
    ap.add_argument("--poll-seconds", type=int, default=30)
    ap.add_argument(
        "--log-min-interval",
        type=int,
        default=600,
        help="Min seconds between standalone train.jsonl uploads",
    )
    ap.add_argument("--block-mib", type=int, default=16)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument(
        "--once", action="store_true", help="Run preflight + one sync pass and exit"
    )
    args = ap.parse_args()

    watch_dir = Path(args.watch_dir)
    store = AzureCheckpointStore(
        {
            "container": args.container,
            "prefix": args.prefix,
            "block_mib": args.block_mib,
            "concurrency": args.concurrency,
        },
        prefix=args.prefix,
        root=Path(args.root),
    )

    store.preflight()
    print(
        f"[AZURE-SYNC] Preflight OK -> {store.describe()} | watching {watch_dir}",
        flush=True,
    )

    last_uploaded: dict[str, tuple[int, int]] = {}
    last_log_push = 0.0

    while True:
        pushed_any_ckpt = False
        for fname in CHECKPOINT_FILES:
            fpath = watch_dir / fname
            sig = _sig(fpath)
            if sig is None or sig == last_uploaded.get(fname):
                continue
            stable = _is_stable(fpath, wait_s=5.0)
            if stable is None or stable == last_uploaded.get(fname):
                continue
            try:
                res = store.upload(fpath, metadata={"source": "runpod_basin_215m"})
                last_uploaded[fname] = stable
                pushed_any_ckpt = True
                print(
                    f"[AZURE-SYNC] OK {fname} -> {res['blob']} "
                    f"({res['bytes'] / 1e6:.1f} MB in {res['seconds']:.1f}s, {res['mib_per_second']:.1f} MiB/s, "
                    f"sha256={res['sha256'][:12]}...)",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"[AZURE-SYNC WARN] Failed uploading {fname}: {type(exc).__name__}: {exc}",
                    flush=True,
                )

        now = time.time()
        for fname in LOG_FILES:
            fpath = watch_dir / fname
            sig = _sig(fpath)
            if sig is None or sig == last_uploaded.get(fname):
                continue
            if (
                not pushed_any_ckpt
                and (now - last_log_push) < args.log_min_interval
                and not args.once
            ):
                continue
            stable = _is_stable(fpath, wait_s=2.0)
            if stable is None:
                continue
            try:
                res = store.upload(fpath, metadata={"source": "runpod_basin_215m"})
                last_uploaded[fname] = stable
                last_log_push = time.time()
                print(
                    f"[AZURE-SYNC] OK {fname} -> {res['blob']} ({res['bytes'] / 1e3:.1f} KB in {res['seconds']:.1f}s)",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"[AZURE-SYNC WARN] Failed uploading {fname}: {type(exc).__name__}: {exc}",
                    flush=True,
                )

        if args.once:
            break
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
