# wakeUp

**Given a ship's AIS track, decide whether it was tampered with — and how.**
wakeUp detects spoofed / anomalous vessel tracks (position jumps, kinematically
impossible motion, identity swaps, replays, and gradual drift) end to end:
labelled tampering generation, kinematic-consistency features, a family of
detectors from physics rules to Transformers, and a leak-free held-out
evaluation that measures how reliably each one catches each kind of tampering.

## Highlights

- **Five parameterised tampering injectors** with per-point and per-window
  labels, deterministic by construction and tested harder than anything else in
  the repo — the labels are what every reported number rests on.
- **Six detectors under one uniform `fit`/`score` contract** (larger score =
  more likely tampered): kinematic physics rule, IsolationForest,
  logistic-on-features, supervised Transformer, reconstruction-only Transformer,
  and a hybrid (features ⊕ learned embedding) — all driven by the same harness.
- **A leak-free protocol**: overlapping windows share points, so all splits are
  by *vessel*, and every detector moves onto the held-out split together so the
  columns stay comparable.
- **A controlled representation × supervision ablation** that pins down what
  actually makes detection work: supervised training on labelled tampering, most
  of it captured by a linear classifier on 27 hand features (see below).
- **A self-contained visual dashboard** (`make dashboard`): vessel tracks with
  the injected tampering drawn on them and held-out detector scores — one HTML
  file, inline SVG, zero dependencies, opens straight from `file://`.
- **Fully offline, one command, seeded end-to-end**, with a physics-based
  synthetic fleet and a thin adapter for real MarineCadastre data.

## Reproduce in one command

```bash
pip install -e ".[dev]"          # core + test deps (torch is an optional extra)
python scripts/run_milestone.py  # generate → tamper → feature → detect → figures
```

More:

```bash
python scripts/run_milestone.py --single-attack position_jump   # one tampering type
pip install -e ".[learned]"                                     # torch, for the learned detectors
python scripts/run_milestone.py --transformer                   # + supervised Transformer, held-out
python scripts/run_ablation.py --hybrid                         # representation × supervision grid
python scripts/run_dashboard.py                                 # visual dashboard (HTML)
python scripts/run_milestone.py --real-csv PATH.csv             # run on a real MarineCadastre day
```

`make milestone` / `transformer` / `ablation` / `dashboard` wrap the same
commands. Outputs land in `data/processed/` (`results.json`, `ablation_*.csv`)
and `figures/` (PR curves, score histograms, worked tampering example).

## Pipeline

```
synthetic fleet ─► clean / resample / window ─► inject labeled tampering
       │                                              │
       └────────────── (or real MarineCadastre CSV) ──┘
                                    │
                     kinematic-consistency features
                                    │
     detectors: rule · IForest · logistic · Transformer · recon-Tf · hybrid
                                    │
        held-out-by-vessel per-attack PR-AUC / ROC-AUC + figures
```

Everything after ingest operates on one canonical schema
(`mmsi, timestamp, lat, lon, sog, cog, heading`), so synthetic and real AIS
flow through identical code, fully offline.

## What it detects

All numbers are held-out by vessel, PR-AUC, each tampering type scored against
genuine windows only.

### Synthetic fleet (seed 1234), default severities

| tampering | KinematicRule | IsolationForest | Logistic (sup.) | Transformer (sup.) |
|---|---|---|---|---|
| position_jump | 1.00 | 1.00 | 1.00 | 1.00 |
| kinematic_impossible | 1.00 | 1.00 | 1.00 | 1.00 |
| replay | 1.00 | 1.00 | 1.00 | 1.00 |
| identity_swap | 0.77 | **0.97** | 1.00 | 1.00 |
| gradual_drift | 0.64 | **0.97** | 1.00 | 1.00 |

The physics rule saturates on gross violations but slips on the two subtle
families; IsolationForest over the 27 kinematic-consistency features recovers
them, and the supervised detectors catch everything. The synthetic fleet is
perfectly self-consistent (no position noise), so these are optimistic — real
AIS is the real test.

### Real AIS (`AIS_2022_01_01`, one mid-Atlantic day, 59 vessels)

| tampering | IForest (unsup.) | Logistic (sup.) | Transformer (sup.) |
|---|---|---|---|
| position_jump | 0.65 | 0.99 | 1.00 |
| kinematic_impossible | 1.00 | 1.00 | 1.00 |
| replay | 0.34 | 0.97 | 1.00 |
| identity_swap | 0.30 | 0.70 | 0.70 |
| gradual_drift | 0.07 | 0.15 | **0.73** |
| **overall** | 0.68 | 0.89 | **0.96** |

Real sensor noise and receiver gaps bury the subtle tampering for the
*unsupervised* detector — everything short of a gross kinematic violation drops
toward chance. **Supervised training buys it back:** a linear classifier on the
27 features lifts overall PR-AUC to 0.89, and the Transformer to 0.96, adding a
real edge on `gradual_drift` where per-point structure survives the jitter.

### The ablation: what actually makes detection work

The four cells over representation × supervision, one held-out split, the two
supervised cells sharing a linear head:

|  | unsupervised | supervised |
|---|---|---|
| **hand features** | IsolationForest | Logistic |
| **learned sequence** | ReconTransformer | Transformer |

The takeaway for building a real detector: **train on labelled tampering.** A
linear classifier on the hand features already does most of the job — cheap,
trains in seconds, no torch — and the Transformer adds a narrow edge only at the
subtlest end (on real data, on `gradual_drift`). Unsupervised, the
reconstruction Transformer is the weakest cell everywhere: a reconstruction
objective is structurally blind to a smooth uniform drift, which is exactly why
the main Transformer carries a classification head. `--hybrid` adds a fifth cell
(features ⊕ pooled embedding) that matches the better single representation
throughout.

## Layout

```
src/wakeUp/
  geo.py            great-circle geometry (haversine, bearing, destination)
  config.py         dataclass config + global seed helper
  data/             synthetic generator + clean/resample/window pipeline + real ingest
  attacks/          5 labeled tampering injectors (the eval backbone)
  features/         kinematic-consistency features + sequence tensors
  models/           rule, IsolationForest, logistic, Transformer, recon-Tf, hybrid
  eval/             metrics, ablation grid, dashboard, splits, figures
scripts/            run_milestone.py · run_ablation.py · run_dashboard.py
configs/default.yaml       experiment config
tests/                     pytest suite (attacks tested hardest)
docs/PLANNING.md           goal, what's built, and the roadmap
```

## Tests

```bash
python -m pytest
```

The tampering injectors and geometry/feature math carry the bulk of the
coverage, since the labels they produce are what every reported metric depends
on.

## Roadmap

The near-term goal is turning the benchmark into a usable detector: a `predict`
path that takes a raw track and returns tampered/genuine + type, more real-data
days to firm up generalisation, and better subtle-tampering detection on noisy
real AIS. A temporal GNN over co-located vessels is the stretch model. Full
detail in [`docs/PLANNING.md`](docs/PLANNING.md).

## License

MIT.
