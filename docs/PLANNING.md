# wakeUp — Detailed Planning Document

**Goal.** Detect spoofed / anomalous AIS vessel tracks — position jumps,
kinematically impossible motion, identity swaps, replay, and gradual drift —
using a sequence model backed by kinematic-consistency features. The
deliverable is a *reproducible benchmark* plus paper-ready results targeting
IEEE OCEANS / IEEE Access.

**Stack.** Python, pandas/Polars, PostGIS (optional), PyTorch, scikit-learn,
PyTorch Geometric (temporal GNN).

**Status legend:** ✅ done · 🔨 in progress · ⬜ planned

---

## Design principles

1. **The attack generator is the eval backbone.** Every reported number is
   only as trustworthy as the labels. The injector module
   (`src/wakeUp/attacks/`) is parameterised, deterministic, and unit-tested
   harder than anything else in the repo.
2. **Source-agnostic pipeline.** Everything after ingest operates on one
   canonical schema (`mmsi, timestamp, lat, lon, sog, cog, heading`), so
   synthetic and real AIS flow through identical code.
3. **Reproducible offline.** A physics-based synthetic fleet generator lets the
   full benchmark run with no network access; real MarineCadastre / DMA data
   drops in through a thin adapter.
4. **Determinism everywhere.** One global seed helper seeds Python, NumPy and
   PyTorch; every injector takes an explicit `rng`.
5. **Honest evaluation.** Per-attack-type breakdowns (each scored vs clean
   windows only), robustness sweeps over attack subtlety, and ablations
   separating hand-built features from learned representations.

---

## Phase 0 — Scaffold ✅

- [x] `src/wakeUp/` package (data / attacks / features / models / eval).
- [x] `configs/` (YAML today; Hydra structured configs planned — dataclass
      config loader already mirrors the Hydra group layout).
- [x] `tests/`, `notebooks/`, `scripts/`.
- [x] `Makefile` targets: `install`, `data`, `features`, `train`, `eval`,
      `figures`, `milestone`, `milestone-jump`, `robustness`, `lstm`,
      `transformer`, `ablation`, `latency`, `dashboard`, `pages`, `test`,
      `lint`, `clean`.
- [x] Deterministic seeds (`config.set_global_seed`).
- [ ] Logging: no run logger yet — results land as `results.json` /
      `robustness.csv` artefacts. CSV run logger, then W&B behind an optional
      flag. ⬜
- **Deps:** `pyproject.toml` with a minimal core and `[learned]` (torch),
  `[gnn]` (torch-geometric, Phase 4 stretch only), `[config]`, `[dev]` extras
  so the milestone installs light. The core path — synthetic data, attacks,
  features, rule + IsolationForest, figures — needs no torch.

## Phase 1 — Data ✅ (synthetic) / 🔨 (real ingest)

- [x] Canonical schema + MarineCadastre CSV adapter
      (`data/pipeline.load_marinecadastre_csv`).
- [x] Physics-based synthetic fleet generator with bounded turn-rate /
      acceleration and self-consistent SOG/COG (`data/synthetic_ais.py`).
- [x] **Clean:** validity filter, dedup on `(mmsi, timestamp)`, drop
      `< min_track_points` tracks.
- [x] **Resample:** per-MMSI onto fixed cadence; circular interpolation for
      COG (unwrap → interp → rewrap); `gap_s` preserves true sensor gaps.
- [x] **Window:** fixed-length overlapping windows → per-point frame with
      `window_id` / `point_idx`. Stored as parquet.
- [x] **Split on gaps** (`split_on_gaps` / `drop_short_segments`, config
      `max_gap_s`): break each track at silences longer than the threshold and
      resample/window per segment, so no resampled point and no window spans a
      real receiver dropout. Without it, resampling *fills in* a multi-hour
      silence with fabricated smooth motion which is then labelled clean — a
      false negative manufactured by the pipeline. `max_gap_s=None` (the
      default) disables splitting: the synthetic fleet is gap-free, so every
      recorded number below is unaffected, and the milestone reproduces
      exactly. Real ingest should set it (~600 s).
- [x] **Study-area crop** (`crop_to_bbox`, config `crop_to_region`): filter
      fixes to `region_bbox` during cleaning, before the short-track filter so
      a track the crop guts is dropped whole rather than kept as a stub. Real
      AIS arrives by zone or by day, not by study area, and the extra vessels
      in a whole-zone download redefine "normal" for every detector fitted on
      it. It is a *row* filter, so a vessel that leaves the box and returns
      keeps both stretches and gains a hole in the middle — which is precisely
      the fabricated-motion hazard `split_on_gaps` exists for, so the two
      belong on together for real ingest (`tests/test_region_crop.py` pins that
      interaction). **Off by default, and unlike the gap split it is not a
      no-op:** synthetic vessels start inside the box and then integrate out of
      it, so enabling it on the default fleet keeps only 41.8% of cleaned fixes
      and 46.4% of windows (1760 → 817), and 4 of 40 vessels leave entirely
      (per-vessel retention 7.4% / 41.9% / 98.6% min / median / max). Every
      recorded number below is `crop_to_region=False`, verified by re-running
      the milestone unchanged.
- [x] Ingest one real region (MarineCadastre) end-to-end 🔨 — the baselines
      **and** the held-out representation × supervision ablation are now run on
      real AIS (all three runners share a `--real-csv` path via
      `data.pipeline.load_raw_fleet`); the *subtlety sweeps* and *latency* on
      real data are still pending. Source: `AIS_2022_01_01.csv`
      (MarineCadastre national daily, 7.24 M fixes), cropped to the default
      `region_bbox` (mid-Atlantic, [36, -75.5, 37.5, -73.5]) → 17,297 fixes /
      59 vessels, then run with the real-AIS settings (`crop_to_region=True`,
      `max_gap_s=600`) via `run_milestone.py --real-csv`. After clean / gap-
      split / window: **1,244 windows**. Real result confirms the synthetic
      knees were optimistic (see the real-data block under First milestone):
      at the *default gross* severities that saturate to 1.00 on the synthetic
      fleet, IsolationForest PR-AUC collapses to 0.66 (jump), 0.24 (id-swap),
      0.22 (replay), 0.06 (drift, ≈chance); only `kinematic_impossible` stays
      at 1.00. Sensor jitter and real receiver gaps bury every attack signal
      short of a gross physics violation.
- [ ] Optional PostGIS load for spatial neighbour queries (Phase 4 GNN). ⬜

## Phase 2 — Synthetic attack generator ✅

Each injector is parameterised + toggleable, emits per-point **and** per-window
labels, and has a `forge_velocity` switch for the harder variant where the
spoofer also fakes a self-consistent SOG/COG.

| Attack | Mechanism | Primary detection signal |
|---|---|---|
| `position_jump` | teleport a contiguous span by `jump_km` | Δposition ≫ reported SOG at boundary |
| `kinematic_impossible` | inflate step spacing ×`speed_multiplier` | implied speed / accel over physical limit |
| `identity_swap` | splice a donor vessel's motion under same MMSI | dynamics discontinuity mid-window |
| `replay` | paste an earlier same-track segment | position back-jump + repeated geometry |
| `gradual_drift` | ramp a 0→`drift_total_km` offset | slow divergence; SOG/COG stay ~consistent (subtle) |

- [x] `build_attacked_dataset` corrupts a `contamination` fraction, assigns
      window labels, handles donor selection for identity swap.
- [x] Unit tests assert labels, physical detectability, shape preservation,
      determinism, and contamination rate (`tests/test_attacks.py`).

## Phase 3 — Features ✅

- [x] Per-point kinematics: implied speed (Δpos), acceleration, turn-rate,
      and the key **consistency residuals** — reported SOG vs implied speed,
      reported COG vs implied bearing — plus gap detection.
- [x] Fixed-length window feature vector (robust aggregates + fraction of
      points over each physical limit): 27 features, stable column order.
- [x] Sequence tensors `(window, point, channel)` normalised per-channel for
      the learned models (`features/sequences.py`: `SequenceTensorizer` with
      train-only fit/transform stats; 7 kinematic channels, tested for shape,
      alignment, finiteness, determinism, and no train/test leakage).

## Phase 4 — Models ✅ (rule / iforest / LSTM-AE / Transformer) / ⬜ (GNN stretch)

- [x] Kinematic-threshold rule detector (worst-violation ratio → ranking).
- [x] IsolationForest over the window feature matrix (scaled).
- [x] LSTM-autoencoder over the sequence tensors, reconstruction error as the
      anomaly score (`models/sequence_ae.py`). Accepts either the per-point
      windows frame (tensorising internally with train-only stats) or a
      prebuilt `(N, L, C)` array; CPU + explicit-`rng` batching so runs are
      bitwise reproducible. Opt-in via `--lstm`; needs the `learned` extra.
- [x] **Main:** Transformer encoder over track windows with **both** a
      reconstruction head and a classification head (`models/transformer.py`).
      Fixed sinusoidal positional encoding, `norm_first` pre-LN blocks,
      class-rebalanced BCE. `fit(X)` trains reconstruction only and stays
      unsupervised (so the robustness harness drives it unchanged);
      `fit(X, supervised=True)` adds the classification loss and **must** be
      scored on held-out vessels.
- [ ] **Stretch:** temporal GNN over co-located vessels for spatial context. ⬜

All detectors expose `fit` / `score` where larger score == more anomalous, so
the eval harness treats them uniformly. Two opt-in class attributes let the
harnesses adapt without special-casing: `consumes_windows` (wants the
per-point frame, not the aggregated feature matrix) and `supports_supervision`
(can train with labels when the harness runs a held-out protocol).

## Phase 5 — Eval ✅ (on synthetic; re-run on real data pending Phase 1)

- [x] Per-attack-type PR-AUC / ROC-AUC and FPR at fixed recall (each attack
      scored against clean windows only).
- [x] Overall metrics + JSON results dump.
- [x] Robustness curves: sweep `jump_km`, `speed_multiplier`,
      `drift_total_km` → degradation curves (`eval/robustness.py`:
      `sweep_attack_severity` / `run_robustness_sweeps`, plotted by
      `plot_robustness_curves`, run via `--robustness` / `make robustness`).
      Same windows corrupted at every severity, so the curve isolates
      subtlety rather than sampling noise.
- [x] Held-out protocol for the supervised arm (`eval/splits.py`). Splits **by
      vessel**, not by window: `window_stride < window_len`, so consecutive
      windows share points and a window-level split would leak. `--transformer`
      runs every detector under one held-out protocol so the supervised column
      stays comparable; `sweep_attack_severity(holdout=True)` does the same
      inside the sweeps.
- [x] Detection latency (`eval/latency.py`, `scripts/run_latency.py`,
      `make latency`): held-out windows replayed as streams; per prefix length
      the alarm threshold is recalibrated to a fixed clean-window FPR (score
      distributions shift as windows grow, so a single full-window threshold
      would let short prefixes alarm for free), and latency is
      points-from-onset to the first alarming prefix. Alarms on prefixes with
      no attacked points yet are false positives, not detections; misses stay
      in the table so detection rate and latency read together. Detectors fit
      once on full-length train windows, scored on prefixes — the
      offline-train / streaming-score deployment shape.
- [x] Ablation: features-only vs learned × unsupervised vs supervised, as a 2×2
      under one held-out split (`eval/ablation.py`, `scripts/run_ablation.py`).
      Decomposes the Transformer's gain into a learned-representation axis and a
      supervision axis; the two supervised cells share a linear head so the
      comparison holds the classifier fixed. `--hybrid` adds the fifth cell:
      `HybridDetector`, a logistic head over the 27 hand features ⊕ the
      Transformer's mean-pooled encoder embedding (the exact vector `cls_head`
      sees), encoder trained identically to the supervised Transformer cell —
      so any gain over Logistic is the appended embedding, any gain over the
      Transformer is the appended features, classifier linear throughout.

## Phase 6 — Deliverable 🔨

- [x] `figures/` auto-generated: `pr_curves.png`, `score_hist_iforest.png`,
      `attack_example_jump.png`, `robustness_curves.png` (log-x degradation
      panel per swept knob, written by `--robustness`), and
      `ablation_curves.png` (the same panel over the ablation grid, written by
      `run_ablation.py --sweeps`).
- [x] README with reproduce-in-one-command.
- [x] Visual dashboard (`eval/dashboard.py`, `scripts/run_dashboard.py`,
      `make dashboard`): one self-contained HTML file (inline SVG + vanilla
      JS, no network, opens from `file://`) with four panels — vessel tracks
      with spoof segments overlaid (click-to-focus), held-out score strips +
      per-attack PR-AUC table, severity-sweep curves, and latency. Track/score
      panels are computed fresh and held-out; sweep/latency panels read the
      `data/processed/*.csv` artifacts when present and degrade to hints when
      absent. Torch-free.
- [x] Published via GitHub Pages from `main:/docs` — `make pages` renders the
      dashboard and copies it to `docs/index.html`. Note the `dashboard` target
      does *not* pass `--transformer`, so the published page carries score
      strips for the rule / IsolationForest / Logistic cells only (its sweep
      and latency panels still show the Transformer, since those read the CSVs).
- [x] Paper skeleton: methods, benchmark table, robustness plots
      (`docs/PAPER.md`) — IEEE OCEANS / IEEE Access target, all eight sections
      structured and populated from the logged synthetic results (seed 1234),
      with a figure/table checklist and the real-data column left as an explicit
      **[TODO]** (§6.7) rather than filled with invented numbers.

---

## First milestone (defensible slice) ✅

**Phases 0–2 + IsolationForest baseline + one attack type end-to-end, plotted.**

Delivered and reproducible via `python scripts/run_milestone.py`
(`--single-attack position_jump` for the strict single-attack slice). Produces
the metrics table, PR curves, score histogram, and the worked position-jump
example figure. The full five-attack run is included as well.

**Representative result (synthetic, seed 1234).** On clean self-consistent
tracks the rule baseline already saturates on gross violations
(jump / kinematic / replay ≈ 1.00 PR-AUC) but degrades on the subtle attacks
(gradual drift ≈ 0.64, identity swap ≈ 0.77), while IsolationForest recovers
them (≈ 0.97 each). That gap is the intended story and the motivation for the
learned sequence models in Phase 4 — and the robustness sweeps in Phase 5 are
what make the benchmark discriminative rather than saturated.

**LSTM-autoencoder result (synthetic, seed 1234, `--lstm`) — a negative one.**
Per-attack PR-AUC / ROC-AUC: kinematic_impossible 1.00 / 1.00, identity_swap
0.68 / 0.95, replay 0.66 / 0.99, position_jump 0.35 / 0.93, gradual_drift
0.04 / 0.58 (overall 0.74 / 0.89). It is **beaten by IsolationForest on every
attack**, and on gradual drift it is at chance.

This is a property of the objective, not an untrained model: the loss
converges (0.81 → 0.50), and sweeping capacity from `lstm_hidden` 8 to 64 and
epochs 40 to 150 leaves drift PR-AUC pinned at 0.04–0.05 while *more* capacity
makes it slightly worse (0.049 → 0.039) — the textbook autoencoder-for-anomaly-
detection failure, where the model learns to reconstruct the anomalies too.

The per-attack pattern is the informative part: reconstruction error catches
**discontinuities** (kinematic_impossible saturates, replay/identity_swap reach
0.99/0.95 ROC) and is blind to **smooth global offsets** — a gradual drift
perturbs every channel by a near-constant amount, which a sequence model
reconstructs exactly as easily as clean motion. Aggregate features see that
offset as an obvious shift in `speed_resid_mean`; a reconstruction objective
cannot. That argues the Transformer should carry a *classification* head
alongside reconstruction, and it is the concrete motivation for the
features-vs-learned-vs-hybrid ablation.

**Transformer result (synthetic, seed 1234, `--transformer --robustness`).**
Trained on 28 vessels (1232 windows), scored on 12 unseen vessels (528
windows, 72 positives). At the default severities it reaches **1.00 PR-AUC on
all five attacks** — including `gradual_drift`, where the LSTM-AE was at
chance (0.04). The classification head is exactly the fix the AE result
predicted: reconstruction alone cannot see a smooth global offset, a
discriminative head can.

But IsolationForest *also* scores 1.00 on every attack at those settings, so
the headline table cannot separate them. The severity sweep can (held-out
PR-AUC, all detectors on the same split):

| knob | value | KinematicRule | IsolationForest | Transformer |
|---|---|---|---|---|
| `jump_km` | 0.001 | 0.13 | 0.17 | 0.13 |
| | 0.005 | 0.14 | 0.27 | **0.74** |
| | 0.010 | 0.15 | 0.56 | **0.95** |
| | 0.050 | 0.25 | 0.93 | **1.00** |
| `speed_multiplier` | 1.01 | 0.15 | 0.25 | **0.98** |
| | 1.10 | 0.26 | 0.67 | **1.00** |
| `drift_total_km` | 0.02 | 0.12 | 0.19 | **0.30** |
| | 0.05 | 0.13 | 0.27 | **0.81** |
| | 0.10 | 0.14 | 0.58 | **0.99** |

The Transformer moves the detection knee roughly **one order of magnitude
subtler** on every family, and on `kinematic_impossible` it is essentially
saturated (0.98) at a 1.01× speed inflation that the physics rule cannot see at
all. It only collapses to the others at `jump_km` 0.001 — a 1 m displacement,
below any physically meaningful spoof.

**The comparison is not apples-to-apples, and should not be reported as one.**
The Transformer is *supervised*: it sees attack labels during training, which
the rule and IsolationForest never do. The honest claim is "supervision buys
about a decade of attack subtlety on this benchmark", not "the Transformer is
a better anomaly detector". The features-vs-learned-vs-hybrid ablation is what
would decompose that gain, and an unsupervised Transformer arm
(`fit()` without `supervised=True`) is the matched control.

**Robustness result (synthetic, seed 1234, `--robustness`).** PR-AUC vs attack
severity, base rate 0.15. The headline settings sit far into the saturated
regime; the informative region is one to three orders of magnitude subtler:

| knob | detector | subtle end → gross end |
|---|---|---|
| `jump_km` 0.001 → 8.0 | KinematicRule | 0.18 → 1.00 (knee ≈ 0.1 km) |
| `jump_km` 0.001 → 8.0 | IsolationForest | 0.18 → 0.99 (knee ≈ 0.01 km) |
| `speed_multiplier` 1.01 → 6.0 | KinematicRule | 0.20 → 1.00 (knee ≈ 1.25×) |
| `speed_multiplier` 1.01 → 6.0 | IsolationForest | 0.28 → 1.00 (knee ≈ 1.1×) |
| `drift_total_km` 0.02 → 3.0 | KinematicRule | 0.17 → 0.77 |
| `drift_total_km` 0.02 → 3.0 | IsolationForest | 0.19 → 0.92 |

Two things the flat table hid. (a) IsolationForest leads the rule by roughly a
decade of severity on `position_jump` and dominates across the whole
`gradual_drift` ladder — the learned-vs-physics gap is a *shift in the
detection threshold*, not a fixed offset. (b) On `kinematic_impossible` the
curves cross near 1.5×: the physics rule is strictly better once the violation
is gross, since that is exactly what it tests. Because the synthetic fleet is
perfectly self-consistent, these knees are optimistic; real AIS position noise
should push them right, and quantifying that shift is the point of the Phase 1
real-data ingest.

**Ablation result (synthetic, seed 1234, `run_ablation.py --sweeps`) — the one
that reframes the headline.** The 2×2 over representation × supervision, all
four cells on one held-out split. At the default (saturated) severities three of
the four cells hit 1.00 PR-AUC on every attack; only the *unsupervised learned*
cell lags (overall 0.75), so the grid has to be read on the sweeps.

Held-out PR-AUC across the subtlety ladders (subtle → gross):

| knob | value | IForest (feat/uns) | Logistic (feat/sup) | ReconTf (seq/uns) | Transformer (seq/sup) |
|---|---|---|---|---|---|
| `jump_km` | 0.005 | 0.27 | **0.64** | 0.19 | **0.76** |
| | 0.010 | 0.56 | **0.97** | 0.31 | **0.96** |
| | 0.050 | 0.93 | **1.00** | 0.72 | **1.00** |
| `speed_multiplier` | 1.01 | 0.25 | 0.67 | 0.17 | **0.97** |
| | 1.05 | 0.54 | **1.00** | 0.33 | **1.00** |
| `drift_total_km` | 0.05 | 0.27 | **0.81** | 0.17 | **0.82** |
| | 0.10 | 0.58 | **0.99** | 0.25 | **0.99** |

The decomposition it forces:

1. **The decade-of-subtlety gain is supervision, not the learned
   representation.** A *linear classifier on the 27 hand features* (Logistic)
   tracks the supervised Transformer almost column-for-column — jump, kinematic,
   and drift knees all land within noise of each other. The earlier
   "Transformer ≫ IsolationForest" sweep was a supervised model measured against
   unsupervised baselines; with the matched supervised-features control in the
   grid, most of that gap moves onto the *supervision* axis. The honest headline
   is now "**supervision** buys ~a decade of subtlety here, and hand features
   capture almost all of it" — the sequence model is not what earns it.
2. **The learned representation's marginal value is small and localised.**
   Holding supervision fixed (Logistic → Transformer), the encoder adds a real
   but narrow edge only at the extreme-subtle end of the *discontinuity* attacks
   — `speed_multiplier` 1.01× (0.97 vs 0.67) and `jump_km` 0.005 (0.76 vs 0.64),
   where per-point structure survives that the window aggregates smooth away. On
   `gradual_drift` the two are indistinguishable.
3. **Unsupervised, the learned arm is the worst cell everywhere.** ReconTf sits
   below unsupervised IsolationForest on every ladder and is near-blind to smooth
   offsets (drift 0.15 → 0.70 across its whole range), saturating only on
   `kinematic_impossible`. This reproduces the LSTM-AE blind spot exactly:
   reconstruction sees discontinuities and cannot see a uniform shift.

So the efficient frontier on this benchmark is **supervised hand features**, not
the Transformer — a cheaper model reaching the same knees. The Transformer earns
its place only where per-point detail matters at the very subtle end, and that
is the defensible, narrow claim to make for it. The open question the ablation
raises is whether a **hybrid** (features ⊕ pooled encoder embedding) recovers
that thin learned edge on top of the features' supervision without paying full
sequence-model cost — the next ablation slice. All knees are optimistic on the
self-consistent synthetic fleet; the Phase 1 real-data ingest is what tests
whether the features-vs-learned gap widens once positions carry sensor noise.

**Hybrid result (synthetic, seed 1234, `run_ablation.py --sweeps --hybrid`) —
the ablation's answer.** The fifth cell (logistic head on the 27 hand features
⊕ the supervised Transformer's mean-pooled embedding, one held-out split with
the rest of the grid) matches the **better** of the two supervised single-
representation cells on every rung of every ladder:

| knob | value | Logistic | Transformer | Hybrid |
|---|---|---|---|---|
| `jump_km` | 0.005 | 0.64 | 0.76 | 0.74 |
| | 0.010 | 0.97 | 0.96 | 0.96 |
| `speed_multiplier` | 1.01 | 0.67 | 0.97 | **0.98** |
| `drift_total_km` | 0.05 | 0.81 | 0.82 | 0.81 |
| | 0.10 | 1.00 | 0.99 | 0.99 |

So the representations are **complements, not substitutes**: the embedding
carries per-point discontinuity structure the window aggregates smooth away
(the 1.01× / 5 m regime), the features carry everything else, and a linear
head over the concatenation attains the ceiling of both with no loss anywhere.
Caveats: the hybrid still pays full encoder training cost (its win is
accuracy-dominance, not cheapness), and its edge over plain Logistic lives
only in the extreme-subtle discontinuity regime — at every other severity
supervised hand features alone remain the efficient frontier.

**Detection-latency result (synthetic, seed 1234, `run_latency.py
--transformer`, held-out vessels, 5% clean-window FPR, 60 s cadence).** Median
points from onset to first alarm / detection rate, per attack family:

| detector | jump | kinematic | replay | id-swap | drift |
|---|---|---|---|---|---|
| KinematicRule | 0 / 1.00 | 0 / 1.00 | 0 / 1.00 | 0 / **0.79** | 3 / **0.67** |
| IsolationForest | 0 / 1.00 | 0 / 1.00 | 0 / 1.00 | 0 / 1.00 | 3 / 1.00 |
| Logistic | 0 / 1.00 | 1 / 1.00 | 0 / 1.00 | 0 / 1.00 | 3 / 1.00 |
| Transformer | 0 / 1.00 | 1 / 1.00 | 0 / 1.00 | 0 / 1.00 | 3 / 1.00 |

At the (saturated) default severities every learned detector alarms at or
within one point of onset while holding the FPR budget, and even gradual drift
is caught 3 points (~3 min) in. The rule detects instantly *when it detects*
but misses a third of drifts and a fifth of identity swaps — the metric's
point is exactly that latency and detection rate must be read together. The
informative follow-up once real data lands: latency at *subtle* severities,
where the families should finally separate.

**Real-data result (MarineCadastre `AIS_2022_01_01`, mid-Atlantic bbox, seed
1234) — the knees were optimistic, as predicted.** One national daily file
(7.24 M fixes) cropped to `region_bbox` → 59 vessels / 17,297 fixes, run with
the real-AIS settings (`crop_to_region=True`, `max_gap_s=600`) →
1,244 windows, 15% contamination. Per-attack PR-AUC at the **default (gross)**
severities — the settings that saturate every unsupervised detector to 1.00 on
the synthetic fleet:

| attack | KinematicRule | IsolationForest | (synthetic IForest) |
|---|---|---|---|
| kinematic_impossible | 1.00 | 1.00 | 1.00 |
| position_jump | 1.00 | 0.66 | 1.00 |
| replay | 0.86 | 0.22 | ~1.00 |
| identity_swap | 0.38 | 0.24 | 0.97 |
| gradual_drift | 0.04 | 0.06 | 0.97 |
| **ALL** | 0.80 | 0.70 | — |

Real AIS carries natural sparsity, receiver gaps and positional jitter that a
self-consistent synthetic fleet does not, so everything short of a gross
kinematic violation (`kinematic_impossible`, still 1.00) is buried: the two
subtle families IsolationForest *recovered* on synthetic (id-swap 0.97, drift
0.97) fall to near chance on real data (0.24, 0.06). This is exactly the
optimism the synthetic knees were flagged for. Two honest caveats: (a) these
are the unsupervised baselines only — the learned sweeps / supervised
ablation / latency on real data are the next slice, and supervision is where
the synthetic story said the subtle-attack recovery actually lives; (b) one
day / one bbox / 59 vessels is a first pass, not a tuned real benchmark.
Reproduce: crop the raw file to the bbox, then
`run_milestone.py --real-csv data/interim/AIS_2022_01_01_bbox.csv`.

**Real-data supervised ablation (MarineCadastre `AIS_2022_01_01`, mid-Atlantic
bbox, seed 1234) — supervision's recovery survives real noise.** The three
learned-arm runners now share one `--real-csv` path (`load_raw_fleet`, which
forces `crop_to_region` + `max_gap_s`), so the representation × supervision grid
runs on real data with no bespoke plumbing. Held-out PR-AUC at the **default
(gross)** severities (1,244 windows / 53 windowed vessels):

| attack | IForest (feat/uns) | Logistic (feat/sup) | ReconTf (seq/uns) | Transformer (seq/sup) |
|---|---|---|---|---|
| position_jump | 0.65 | 0.99 | 0.09 | 1.00 |
| kinematic_impossible | 1.00 | 1.00 | 0.73 | 1.00 |
| replay | 0.34 | 0.97 | 0.06 | 1.00 |
| identity_swap | 0.30 | 0.70 | 0.25 | 0.70 |
| gradual_drift | 0.07 | 0.15 | 0.04 | 0.73 |
| **overall** | 0.68 | 0.89 | 0.34 | 0.96 |

The synthetic headline holds on real data: **supervision buys back the subtle
families that unsupervised IsolationForest lost to sensor noise** — replay
0.34 → 0.97, position_jump 0.65 → 0.99, and the supervised cells lift overall
from 0.68 to 0.89 (features) / 0.96 (learned). Two departures from the
synthetic grid worth flagging. (a) On `gradual_drift` the *learned
representation* now adds a large edge **on top of** supervision (Transformer
0.73 vs Logistic 0.15) — on the clean synthetic fleet the window aggregates
carried drift and the two supervised cells tied, but under real jitter those
aggregates are swamped and per-point structure is what survives, so the
sequence encoder earns its keep here in a way it did not on synthetic. (b)
Unsupervised `ReconTransformer` stays the worst cell everywhere (overall 0.34),
reproducing the reconstruction blind spot. Caveats unchanged: one day / one
bbox, and the *subtle-severity* sweeps + latency on real data are the remaining
slice — this table is only the default-severity grid. Reproduce:
`run_ablation.py --real-csv data/interim/AIS_2022_01_01_bbox.csv`
(add `--sweeps --hybrid` for the full decomposition).

## Next actions

1. ~~**Ablation: features-only vs learned**, including an *unsupervised*
   Transformer arm.~~ **Done** — the 2×2 (`scripts/run_ablation.py`) separates
   the learned representation from supervision; results above.
2. ~~**Hybrid cell** (logistic over hand features ⊕ pooled encoder
   embedding).~~ **Done** — `--hybrid` / `HybridDetector`; results above.
3. ~~Detection latency: points-from-onset to first alarm (Phase 5).~~
   **Done** — `eval/latency.py` streaming-prefix harness; results above.
4. ~~Gap-aware track segmentation, so resampling cannot invent motion across a
   receiver dropout (Phase 1, real-ingest prerequisite).~~ **Done** —
   `split_on_gaps` / `max_gap_s`, off by default so synthetic results are
   unchanged (`tests/test_gap_segmentation.py` pins both the split and the
   no-op).
5. ~~**Region-crop `clean_ais`**, which unpacked `cfg.region_bbox` and then
   ignored it.~~ **Done** — `crop_to_bbox` / `crop_to_region`, off by default
   with the synthetic impact measured (Phase 1 above): it keeps 41.8% of fixes
   and 46.4% of windows, so it is emphatically *not* a no-op and the flag stays
   off for every recorded number.
6. ~~**Paper skeleton:** methods, benchmark table, robustness plots
   (Phase 6).~~ **Done** — `docs/PAPER.md`: eight sections structured for IEEE
   OCEANS / IEEE Access, populated from the logged synthetic results, with a
   figure/table checklist. What remains to *finish* the paper (not the
   skeleton) is the §2 related-work prose and the §6.7 real-data column, both
   folded into actions 7 below.
7. Real MarineCadastre region ingest and re-run (Phase 1) — **baselines and the
   default-severity representation × supervision ablation done** (all three
   runners now take `--real-csv` via `load_raw_fleet`; `AIS_2022_01_01`
   mid-Atlantic, real result recorded above). It closed the central open
   question: supervision's subtle-attack recovery **does** survive real sensor
   noise, and the learned encoder additionally earns a real edge on
   `gradual_drift` under jitter. **Now the front-runner:** the *subtle-severity*
   arm on the same real data — the held-out robustness sweeps
   (`run_milestone.py --real-csv --transformer --robustness`), the ablation
   sweeps (`run_ablation.py --real-csv --sweeps --hybrid`), and
   latency-at-subtle-severities (`run_latency.py --real-csv --transformer`), all
   now runnable. The default table saturates the gross attacks, so the sweeps
   are where the real detection knees land. A second day / a busier bbox would
   also firm up the single-day first pass.
8. **Stretch:** temporal GNN over co-located vessels (Phase 4). Needs the
   `gnn` extra and probably the PostGIS neighbour queries from Phase 1.
