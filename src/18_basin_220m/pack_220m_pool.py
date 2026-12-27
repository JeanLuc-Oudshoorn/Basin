"""Pack the unified Basin-220M real operational training pool (~2.55 GB uncompressed float32):
  1. `neon_real_v3_final` (65,374 tables, 92 sources, 1.56 GB)
  2. `real_add_v4_batteries` Tier 1 (31 sources, 19,477 tables, weight 1.0)
                           + Tier 2 (18 sources, 10,032 tables, weight 0.5)
     (excludes the 13 weak Tier 3 sources unless `--include-battery-tier3` is passed!)
  3. `real_add_v5_cps` Tier 1 (14 sources, 7,550 tables, weight 1.5)
                     + Tier 2 (10 sources, 4,102 tables, weight 0.9)

Strictly verifies 0% source overlap against NASA (14), Operational Benchmark (16), and val_add_v4 (14)!
"""

from __future__ import annotations

import argparse
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

# Strictly forbidden held-out sources (val_add_v5 + operational benchmark)
FORBIDDEN_SOURCES = {
    # val_add_v5 (15 sources: 8 Group A + 7 Group B incl. alfa)
    "icnc_milling",
    "machine_tool_heating",
    "orc_turbogenerator",
    "redox_flow",
    "screw_driving",
    "steel_fatigue_dfos",
    "supercap_discharge",
    "xjtu_sy_bearing",
    "kios_m300",
    "kios_m300_vo",
    "cmu_vtol",
    "cmu_m100",
    "surge_transistors",
    "gan_dpt_s50",
    "alfa",
    # Operational sensor benchmark (16 sources)
    "sanji_spindle",
    "emco_turning",
    "reamed_bores",
    "skf_grinder",
    "qit_ti_milling",
    "kit_gas_turbine",
    "cira_pumps",
    "kaplan_hydro",
    "kassel_motor_bench",
    "planetary_gearbox",
    "rotor_bar_fatigue",
    "reprise_actuator",
    "ebike_pack",
    "rise_second_life",
    "rwth_home_storage",
    "lbnl_building59",
}

V4_BAT_TIER1 = {
    "fairdata_random_current",
    "cambridge_uneven_coin",
    "che_random_discharge",
    "tub_lfp_doe",
    "lifeypo4_wltc_ageing",
    "samsung_20r_fast_charge",
    "mj1_two_stage_fast_charge",
    "calb_nmc_prismatic",
    "morrow_lfp_prismatic",
    "sit_lfp_prismatic",
    "lg_m50t_drive_cycles",
    "lfp_dod_cycling",
    "cooling_ageing_cells",
    "evtol_cells",
    "mcmaster_tesla_2170",
    "mcmaster_taycan_e66",
    "mcmaster_phev_pack_faults",
    "kollmeyer_turnigy_graphene",
    "kollmeyer_samsung_30t",
    "calb_l148n58a_drive_cycles",
    "tub_drive_cycles",
    "tub_internal_temperature",
    "upc_pack_wltp",
    "malaya_18650_cells",
    "a123_lfp_dynamic",
    "grid_bess_racks",
    "storage_station_cells",
    "second_life_ev_packs_fr",
    "nextgen_home_batteries",
    "myanmar_pv_bess",
    "opencem_microgrid",
}
V4_BAT_TIER2 = {
    "parallel_packs_thermal",
    "stanford_parallel_modules",
    "parallel_module_soh",
    "lfp_storage_pack_18s",
    "molicel_p45b_module",
    "lfp_series_pack_pulses",
    "fbg_pouch_cells",
    "active_cooling_cells",
    "melasta_lco_pouch",
    "lg_m50t_rpt",
    "sodium_ion_dynamic",
    "sodium_ion_low_temp",
    "naion_cold_18650",
    "naion_starter_pack",
    "opzs_lead_acid",
    "samsung_30q_knee",
    "sunwoda_cells",
    "nmc_cylindrical_9",
}
V5_CPS_TIER1 = {
    "ceitec_bearing",
    "ferrara_bearing",
    "uia_bearing",
    "ferrara_planetary_gearbox",
    "mstw_endmill",
    "inconel_drilling",
    "chatter_turning",
    "morpho_fan_blade_panel",
    "bondline_cls_fbg",
    "metsupercap_ageing",
    "hybrid_supercap_fastcharge",
    "tractor_mission_profiles",
    "si_engine_emissions",
    "dual_fuel_engine",
}
V6_DRONE_WELD_WEIGHTS = {
    "eurobin_nancy": 2.0,  # NASA descriptor distance 2.80 (closer than 89% of training sources; 52 drone flights!)
    "tandem_gmaw": 0.9,  # Sharp current switching + 14% recorder ZOH flat steps (modest weight per QUALITY.md)
}
V6_DRONE_WELD_NASA_DIST = {
    "eurobin_nancy": 2.80,
    "tandem_gmaw": 4.53,
}
EXISTING_BAT_KEYWORDS = (
    "battery",
    "cell",
    "lfp",
    "nmc",
    "plating",
    "rebelion",
    "autobass",
    "bayreuth",
    "supercap",
    "redox",
)


def _read_table(args):
    idx, path = args
    df = pd.read_parquet(path)
    cols = ["outcome"] + [c for c in df.columns if c.startswith("covariate_")]
    arr = df[cols].to_numpy(dtype=np.float32)
    return idx, np.ascontiguousarray(arr.T)


def _append_collection(
    f_bin,
    cursor: int,
    coll_dir: Path,
    allowed_sources: set[str] | None,
    tier_weights: dict[str, float],
    default_tier_w: float,
    is_battery: bool,
    collection_tag: str,
    workers: int,
    nasa_distances: dict[str, float] | None = None,
) -> tuple[int, list[dict]]:
    tbls = pd.read_parquet(coll_dir / "tables.parquet")
    if allowed_sources is not None:
        tbls = tbls[tbls["source"].isin(allowed_sources)].reset_index(drop=True)
    tbls = tbls[tbls["rows"] >= 176].reset_index(drop=True)
    overlap = set(tbls["source"].unique()) & FORBIDDEN_SOURCES
    if overlap:
        raise ValueError(f"LEAKAGE DETECTED in {collection_tag}: {overlap}")

    paths = [
        (i, coll_dir / "tables" / name / "data.parquet")
        for i, name in enumerate(tbls["table"])
    ]
    rows_out = []
    t0 = time.time()
    chunk = 2000
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for start in range(0, len(paths), chunk):
            part = paths[start : start + chunk]
            for idx, arr in sorted(ex.map(_read_table, part), key=lambda x: x[0]):
                v, r = arr.shape
                f_bin.write(arr.tobytes())
                src = str(tbls.iloc[idx]["source"])
                rows_out.append(
                    {
                        "table": str(tbls.iloc[idx]["table"]),
                        "source": src,
                        "collection": collection_tag,
                        "offset": cursor,
                        "n_vars": int(v),
                        "n_rows": int(r),
                        "nasa_distance": float((nasa_distances or {}).get(src, 2.5)),
                        "tier_weight": float(tier_weights.get(src, default_tier_w)),
                        "is_battery": bool(is_battery),
                    }
                )
                cursor += v * r
            done = min(start + chunk, len(paths))
            if done % 6000 == 0 or done == len(paths):
                print(
                    f"  [{collection_tag}] {done:,}/{len(paths):,} tables | total={cursor * 4 / 1e9:.3f} GB | {time.time() - t0:.1f}s",
                    flush=True,
                )
    return cursor, rows_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--base-pool", default=str(ROOT / "data/02_processed/neon_real_v3_final")
    )
    ap.add_argument(
        "--out-dir", default=str(ROOT / "data/02_processed/basin_220m_real")
    )
    ap.add_argument("--include-battery-tier3", action="store_true")
    ap.add_argument(
        "--append-v6-only",
        action="store_true",
        help="Idempotently append real_add_v6_drone_welding to existing out-dir and emit tiny delta pack",
    )
    ap.add_argument(
        "--delta-dir",
        default="",
        help="Optional dir to write standalone v6 delta (v6_delta.f32 + v6_delta_meta.parquet) for fast pod transfer",
    )
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.append_v6_only:
        out_bin = out_dir / "real_pool.f32"
        meta_path = out_dir / "real_pool_meta.parquet"
        cur_meta = pd.read_parquet(meta_path)
        if set(cur_meta["source"].unique()) & FORBIDDEN_SOURCES:
            raise ValueError("Leakage in existing pool!")
        if args.delta_dir:
            ddir = Path(args.delta_dir)
            ddir.mkdir(parents=True, exist_ok=True)
            with open(ddir / "v6_delta.f32", "wb") as f_d:
                _, d_rows = _append_collection(
                    f_d,
                    0,
                    ROOT / "data/01_real_tables/real_add_v6_drone_welding",
                    None,
                    V6_DRONE_WELD_WEIGHTS,
                    1.0,
                    False,
                    "v6_drone_welding",
                    args.workers,
                    nasa_distances=V6_DRONE_WELD_NASA_DIST,
                )
            pd.DataFrame(d_rows).to_parquet(ddir / "v6_delta_meta.parquet", index=False)
            print(
                f"[DELTA] Wrote {len(d_rows)} tables ({(ddir / 'v6_delta.f32').stat().st_size / 1e6:.2f} MB) -> {ddir}",
                flush=True,
            )
        if "eurobin_nancy" in set(cur_meta["source"].unique()):
            print(
                "[SKIP] eurobin_nancy already present in local real_pool_meta.parquet",
                flush=True,
            )
            return
        cursor = out_bin.stat().st_size // 4
        with open(out_bin, "ab") as f_bin:
            cursor, v6_rows = _append_collection(
                f_bin,
                cursor,
                ROOT / "data/01_real_tables/real_add_v6_drone_welding",
                None,
                V6_DRONE_WELD_WEIGHTS,
                1.0,
                False,
                "v6_drone_welding",
                args.workers,
                nasa_distances=V6_DRONE_WELD_NASA_DIST,
            )
        full_meta = pd.concat([cur_meta, pd.DataFrame(v6_rows)], ignore_index=True)
        full_meta.to_parquet(meta_path, index=False)
        print(
            f"[APPEND DONE] {len(full_meta):,} tables across {full_meta['source'].nunique()} sources -> {out_bin} ({cursor * 4 / 1e9:.3f} GB)",
            flush=True,
        )
        return
    base_dir = Path(args.base_pool)

    prev_meta = pd.read_parquet(base_dir / "real_pool_meta.parquet")
    overlap_base = set(prev_meta["source"].unique()) & FORBIDDEN_SOURCES
    if overlap_base:
        raise ValueError(f"Base pool overlap: {overlap_base}")

    out_bin = out_dir / "real_pool.f32"
    print(f"Copying base pool {base_dir / 'real_pool.f32'} -> {out_bin}...", flush=True)
    shutil.copyfile(base_dir / "real_pool.f32", out_bin)
    cursor = out_bin.stat().st_size // 4

    # Harmonize base metadata
    base_rows = pd.DataFrame(
        {
            "table": prev_meta["table"].astype(str),
            "source": prev_meta["source"].astype(str),
            "collection": "v3_base",
            "offset": prev_meta["offset"].astype(np.int64),
            "n_vars": prev_meta["n_vars"].astype(np.int32),
            "n_rows": prev_meta["n_rows"].astype(np.int32),
            "nasa_distance": prev_meta["nasa_distance"].astype(np.float64)
            if "nasa_distance" in prev_meta.columns
            else 3.0,
            "tier_weight": np.where(
                prev_meta.get(
                    "is_add_v2", pd.Series(False, index=prev_meta.index)
                ).astype(bool),
                1.5,
                1.0,
            ),
            "is_battery": prev_meta["source"]
            .astype(str)
            .str.lower()
            .apply(lambda s: any(k in s for k in EXISTING_BAT_KEYWORDS)),
        }
    )

    bat_allowed = None if args.include_battery_tier3 else (V4_BAT_TIER1 | V4_BAT_TIER2)
    bat_tw = {s: 1.0 for s in V4_BAT_TIER1}
    bat_tw.update({s: 0.5 for s in V4_BAT_TIER2})
    cps_tw = {s: 1.5 for s in V5_CPS_TIER1}

    with open(out_bin, "ab") as f_bin:
        cursor, bat_rows = _append_collection(
            f_bin,
            cursor,
            ROOT / "data/01_real_tables/real_add_v4_batteries",
            bat_allowed,
            bat_tw,
            0.2,
            True,
            "v4_batteries",
            args.workers,
        )
        cursor, cps_rows = _append_collection(
            f_bin,
            cursor,
            ROOT / "data/01_real_tables/real_add_v5_cps",
            None,
            cps_tw,
            0.9,
            False,
            "v5_cps",
            args.workers,
        )
        v6_dir = ROOT / "data/01_real_tables/real_add_v6_drone_welding"
        if v6_dir.exists():
            cursor, v6_rows = _append_collection(
                f_bin,
                cursor,
                v6_dir,
                None,
                V6_DRONE_WELD_WEIGHTS,
                1.0,
                False,
                "v6_drone_welding",
                args.workers,
                nasa_distances=V6_DRONE_WELD_NASA_DIST,
            )
        else:
            v6_rows = []

    full_meta = pd.concat(
        [
            base_rows,
            pd.DataFrame(bat_rows),
            pd.DataFrame(cps_rows),
            pd.DataFrame(v6_rows),
        ],
        ignore_index=True,
    )
    full_meta.to_parquet(out_dir / "real_pool_meta.parquet", index=False)
    print(
        f"\nDONE! Packed {len(full_meta):,} tables across {full_meta['source'].nunique()} sources "
        f"-> {out_bin} ({cursor * 4 / 1e9:.3f} GB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
