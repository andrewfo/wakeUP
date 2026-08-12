# wakeUp — Planning Document

**Goal.** Given a ship's AIS track — its stream of positions, speeds and
courses over time — decide whether the track is **genuine or tampered**, and
if tampered, **which kind** of tampering it is (position jump, kinematically
impossible motion, identity swap, replay, or gradual drift).

Everything else in the repo exists to serve that one goal: we generate tracks
we know the truth about (so we can train and measure a detector), turn each
track into features, and score it. The detector is the product; the synthetic
data, the attacks, and the evaluation are the scaffolding that make a
trustworthy detector possible.

**Stack.** Python, pandas, scikit-learn, PyTorch (optional, for the learned
detectors).

**Status legend:** ✅ done · 🔨 in progress · ⬜ planned

---

## Design principles

1. **Labels are everything.** A detector is only as good as the truth it was
   trained and measured against. The attack injectors (`src/wakeUp/attacks/`)
   are parameterised, deterministic, and the most heavily tested code in the
   repo — they are what produces a *labelled* tampered track from a clean one.
2. **One track format.** After ingest, every track is the same canonical schema
   (`mmsi, timestamp, lat, lon, sog, cog, heading`), so synthetic and real AIS
   run through identical detection code.
3. **Runs offline.** A physics-based synthetic fleet lets the whole thing run
   with no downloads; real MarineCadastre data drops in through a thin adapter.
4. **Deterministic.** One global seed; every injector and model is reproducible.
5. **Honest measurement.** Detection quality is reported per attack family, each
   scored against genuine tracks only, on vessels the detector never trained on.

---

## What's built

### Data (✅ synthetic / 🔨 real)
- Canonical schema + MarineCadastre CSV adapter
  (`data/pipeline.load_marinecadastre_csv`, all runners share `load_raw_fleet`).
- Physics-based synthetic fleet generator with bounded turn-rate / acceleration
  and self-consistent SOG/COG (`data/synthetic_ais.py`).
- Clean → resample → window pipeline (`data/pipeline.py`): validity filter,
  dedup, drop short tracks; per-MMSI resample onto a fixed cadence with circular
  COG interpolation; fixed-length overlapping windows.
- **Gap splitting** (`max_gap_s`, off by default) and **study-area crop**
  (`crop_to_region`, off by default) for real AIS — see the invariants in
  `CLAUDE.md`. Real ingest turns both on; the synthetic fleet leaves them off.
- Real ingest run end-to-end on one MarineCadastre day (`AIS_2022_01_01`,
  mid-Atlantic bbox → 59 vessels / 1,244 windows).

### Tampering generator (✅)
Each injector corrupts a clean track, emits per-point **and** per-window labels,
and has a `forge_velocity` switch for the harder variant where the spoofer also
fakes self-consistent SOG/COG:

| Tampering | Mechanism | What gives it away |
|---|---|---|
| `position_jump` | teleport a span by `jump_km` | Δposition ≫ reported speed at the boundary |
| `kinematic_impossible` | inflate step spacing ×`speed_multiplier` | implied speed / accel over physical limits |
| `identity_swap` | splice a donor vessel's motion under one MMSI | dynamics discontinuity mid-track |
| `replay` | paste an earlier same-track segment | position back-jump + repeated geometry |
| `gradual_drift` | ramp a slow 0→`drift_total_km` offset | slow divergence; speeds stay ~consistent (subtle) |

### Features (✅)
- Per-point kinematics: implied speed, acceleration, turn-rate, and the key
  **consistency residuals** — reported SOG vs implied speed, reported COG vs
  implied bearing (`features/kinematic.py`).
- 27-feature per-window vector (robust aggregates + fraction of points over each
  physical limit), stable column order.
- Sequence tensors `(window, point, channel)` for the learned detectors
  (`features/sequences.py`), normalised per-channel with train-only stats.

### Detectors (✅)
All expose `fit` / `score` with **larger score = more likely tampered**, so one
harness drives them all.

| Detector | Representation | Labels? | Notes |
|---|---|---|---|
| `KinematicRuleDetector` | hand features | no | physics thresholds; the interpretable baseline |
| `IsolationForestDetector` | hand features | no | unsupervised outlier score |
| `LogisticFeatureDetector` | hand features | **yes** | linear classifier — the cheap, strong detector |
| `TransformerDetector` | learned sequence | **yes** | encoder + classification head; the strongest |
| `ReconTransformerDetector` | learned sequence | no | reconstruction-only control |
| `HybridDetector` | features ⊕ embedding | **yes** | linear head over both |

### Evaluation (✅)
- Per-attack PR-AUC / ROC-AUC / FPR@recall, each attack scored against genuine
  windows only (`eval/metrics.py`).
- **Split by vessel, never by window** (`eval/splits.py`): overlapping windows
  share points, so a window-level split would leak. Every detector is trained
  and scored under one held-out-by-vessel protocol.
- Ablation table (`eval/ablation.py`, `scripts/run_ablation.py`): the same
  detectors on one held-out split, so the hand-feature vs learned-sequence and
  unsupervised vs supervised choices can be compared directly.
- Self-contained HTML dashboard (`eval/dashboard.py`, `scripts/run_dashboard.py`):
  vessel tracks with the injected tampering drawn on them + held-out detector
  scores, one offline file.
- Figures (`eval/plots.py`): PR curves, score histograms, worked attack example.

---

## What we can currently detect

All numbers are held-out by vessel, PR-AUC, each attack vs genuine windows.

**Synthetic fleet (seed 1234), default severities.** The supervised detectors
catch every tampering family cleanly (≈1.00 PR-AUC across the board, including
`gradual_drift`). Unsupervised IsolationForest catches the gross families and
recovers the two subtle ones (id-swap ≈0.97, drift ≈0.97); the physics rule
saturates on gross violations but slips on the subtle families
(drift ≈0.64, id-swap ≈0.77). The synthetic fleet is perfectly self-consistent,
so these are optimistic.

**Real AIS (`AIS_2022_01_01`, one day, mid-Atlantic).** Real sensor noise and
receiver gaps bury the subtle tampering for the *unsupervised* detectors — at
the default severities IsolationForest falls to 0.66 (jump), 0.24 (id-swap),
0.22 (replay), 0.06 (drift); only `kinematic_impossible` holds at 1.00. **The
supervised detectors recover them:** held-out on the same real data, the
supervised feature classifier lifts overall PR-AUC to 0.89 and the supervised
Transformer to 0.96 (replay 0.34→1.00, jump 0.65→1.00, drift — where per-point
structure survives real jitter — 0.07→0.73). The practical takeaway: **for
reliable tampering detection on real tracks, train the detector on labelled
tampering; a linear classifier on the 27 kinematic features already does most
of the job, and the Transformer adds an edge on the subtlest drift.**

---

## Roadmap — building toward a usable detector

1. **A real inference path.** Everything today is benchmark-shaped (generate →
   attack → score). Add a `predict` entrypoint: given a raw track (or CSV of
   tracks), window it and return per-window tampered/genuine + the most likely
   tampering type, using a trained detector. This is the step that turns the
   benchmark into a tool. ⬜ **← next**
2. **Firm up real-data detection.** One day / one bbox / 59 vessels is a first
   pass. Run more days and busier regions, and tune the windowing / gap / crop
   settings for real AIS so the detector generalises. 🔨
3. **Subtle tampering on real data.** Drift and identity-swap are the hardest on
   noisy tracks. Measure how subtle a tamper the supervised detectors can still
   catch on real AIS, and improve the features/model where they fall short. ⬜
4. **Stretch: spatial context.** A temporal GNN over co-located vessels, to catch
   tampering that only looks wrong relative to neighbours. Needs the `gnn` extra
   and probably PostGIS neighbour queries. ⬜

---

## Recorded negative result (kept on purpose)

Reconstruction-only sequence models (the `ReconTransformerDetector`, and the
now-removed LSTM autoencoder) are **structurally blind to gradual drift**: a
uniform slow offset perturbs every channel by nearly the same amount, which a
reconstruction objective rebuilds as easily as clean motion. This is why the
main Transformer carries a *classification* head rather than relying on
reconstruction error — the two-head design is the direct fix for this blind
spot. `ReconTransformerDetector` stays in the ablation as the matched control
that demonstrates it.
