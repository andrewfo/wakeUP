"""Features-vs-learned-vs-supervision ablation runner (Phase 5).

Decomposes the headline "supervised Transformer buys a decade of subtlety" claim
into its two confounded causes — the learned sequence representation and access
to labels — with a 2×2 grid scored under one held-out-by-vessel protocol:

                    unsupervised            supervised
    hand features   IForest                 Logistic
    learned         ReconTransformer        Transformer

Run:
    PYTHONPATH=src python scripts/run_ablation.py            # held-out table
    PYTHONPATH=src python scripts/run_ablation.py --hybrid   # + hybrid cell

The learned cells need the ``learned`` extra (torch). Everything is seeded, so
the tables are reproducible.
"""

from __future__ import annotations

import argparse

from wakeUp.config import REPO_ROOT, load_config, set_global_seed
from wakeUp.data import build_dataset, load_raw_fleet
from wakeUp.eval import (
    ablation_cells,
    run_ablation_table,
)


def _pivot_print(df, index, columns, values, fmt="{:.3f}"):
    print(
        df.pivot(index=index, columns=columns, values=values).to_string(
            float_format=lambda v: fmt.format(v)
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="optional YAML config")
    ap.add_argument(
        "--hybrid",
        action="store_true",
        help="add the hybrid cell (linear head on hand features + pooled embedding)",
    )
    ap.add_argument(
        "--real-csv",
        default=None,
        help="ingest a real MarineCadastre CSV instead of the synthetic fleet; "
        "forces the real-AIS pipeline settings (crop_to_region, max_gap_s)",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_global_seed(cfg.data.seed)

    root = REPO_ROOT
    proc_dir = root / cfg.paths["processed"]
    proc_dir.mkdir(parents=True, exist_ok=True)

    if args.real_csv:
        print(f"[1/2] loading real AIS CSV {args.real_csv} -> windows ...")
    else:
        print("[1/2] generating synthetic fleet -> windows ...")
    # load_raw_fleet forces the real-AIS settings (crop + gap split) on cfg.data
    # when --real-csv is given, so build_dataset windows the study area only.
    raw = load_raw_fleet(cfg.data, args.real_csv)
    windows = build_dataset(raw, cfg.data)
    print(
        f"      windows={windows['window_id'].nunique():,}  "
        f"vessels={windows['mmsi'].nunique()}"
    )

    grid = ablation_cells(cfg.model, include_hybrid=args.hybrid)

    print("[2/2] held-out ablation table (all five attacks) ...")
    table = run_ablation_table(
        windows, attack_cfg=cfg.attack, model_cfg=cfg.model, cells=grid
    )
    table.to_csv(proc_dir / "ablation_table.csv", index=False)

    # 2x2 grid: PR-AUC by attack family, columns are the four (rep, sup) cells.
    per_atk = table[table["attack_type"] != "ALL"]
    print("\n=== held-out PR-AUC by attack family (rows) x cell (cols) ===")
    print("    representation × supervision:")
    axes = (
        table[["detector", "representation", "supervision"]]
        .drop_duplicates()
        .set_index("detector")
    )
    for det, row in axes.iterrows():
        print(f"      {det:<18} {row['representation']:<9} {row['supervision']}")
    print()
    _pivot_print(per_atk, index="attack_type", columns="detector", values="pr_auc")
    print("\n=== overall held-out metrics per cell ===")
    overall = table[table["attack_type"] == "ALL"].sort_values(
        ["representation", "supervision"]
    )
    print(
        overall[
            ["detector", "representation", "supervision", "pr_auc", "roc_auc"]
        ].to_string(index=False, float_format=lambda v: f"{v:.3f}")
    )

    print(f"\nDone. Tables -> {proc_dir}/ablation_*.csv")


if __name__ == "__main__":
    main()
