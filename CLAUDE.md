# CLAUDE.md — working notes for wakeUp

**Goal: given a ship's AIS track, detect whether it was tampered with (spoofed /
anomalous), and which kind.** The five attack injectors produce *labelled*
tampered tracks from clean ones — they are the backbone, so the labels and the
held-out evaluation protocol matter more than any single model.

## Running things

The package is **not pip-installed** in the current dev environment — tests and
scripts need `PYTHONPATH=src`:

```bash
PYTHONPATH=src python -m pytest -q
PYTHONPATH=src python scripts/run_milestone.py [--single-attack position_jump]
                                               [--transformer] [--real-csv PATH]
PYTHONPATH=src python scripts/run_ablation.py  [--hybrid] [--real-csv PATH]
PYTHONPATH=src python scripts/run_dashboard.py [--transformer]
```

`--real-csv PATH` (on `run_milestone.py` **and** `run_ablation.py`) swaps the
synthetic fleet for a real MarineCadastre CSV and **forces the real-AIS
settings** — `crop_to_region=True` and, unless the config already set one,
`max_gap_s=600`. Both route through `data.pipeline.load_raw_fleet(cfg.data,
real_csv)`, which dispatches synthetic vs `load_marinecadastre_csv` and applies
those settings via `apply_real_ais_settings`; don't re-inline the config-forcing
in a runner. The file is a *whole-zone/day* download, so crop to `region_bbox`
first (chunk-wise if large — the national daily is ~780 MB) and point
`--real-csv` at the cropped file.

`--transformer` / `--hybrid` need torch (`pip install -e ".[learned]"`). The
installed build is **CPU-only**. Everything else runs without torch;
`wakeUp.models.__getattr__` imports the torch-backed detectors lazily so
`import wakeUp.models` never requires it.

`make milestone` / `make transformer` / `make ablation` / `make dashboard` /
`make test` wrap the same commands (and assume an installed package).

## Canonical schema

Everything after ingest is `mmsi, timestamp, lat, lon, sog, cog, heading`
(+ `segment` after gap splitting, + `gap_s` after resampling, + `window_id` /
`point_idx` after windowing, + `is_attack` / `attack_type` / `window_label`
after injection). Synthetic and real AIS flow through identical code; real data
enters via `data.pipeline.load_marinecadastre_csv`.

**Gap splitting is off by default.** `DataConfig.max_gap_s=None` means one
segment per vessel, which is what every recorded number was produced under —
the synthetic fleet has no silences, so turning it on is a verified no-op there.
Set it (~600 s) for real AIS, where resampling across a dropout fabricates
smooth motion that then gets labelled clean. Grouping in `resample_all` /
`segment_windows` goes through `_group_keys`, so it degrades to plain `mmsi` on
frames that predate the column.

**The study-area crop is off by default too, and it is NOT a no-op.**
`DataConfig.crop_to_region=False` skips the `region_bbox` filter in `clean_ais`.
Turn it on for real AIS (a zone-wide download is not the study area), but never
turn it on and then compare against a recorded synthetic number: synthetic
vessels only *start* inside the box and then integrate out, so on the default
fleet the crop keeps 41.8% of cleaned fixes and 46.4% of windows (1760 → 817)
and loses 4 of 40 vessels entirely. Crop and gap split belong on together —
cropping an out-and-back excursion leaves a hole that resampling would otherwise
interpolate straight across.

## Invariants — do not break these

**Detector contract.** `fit` / `score` where **larger score == more likely
tampered**. The eval harness depends on this being uniform; sklearn's
`score_samples` is higher-for-inliers, hence the negation in
`IsolationForestDetector.score`.

Two opt-in class attributes let harnesses adapt without special-casing names:
- `consumes_windows = True` — hand it the per-point windows frame, not the
  aggregated 27-column feature matrix (the sequence models + `LogisticFeatureDetector`).
- `supports_supervision = True` — it can train with labels when the harness
  runs a held-out protocol (`LogisticFeatureDetector`, `TransformerDetector`,
  `HybridDetector`).

**Determinism.** Every injector takes an explicit `rng`; models seed from
`cfg.seed` and batch via a numpy permutation rather than a DataLoader.
`config.set_global_seed` covers Python/NumPy/torch. Learned models default to
`device="cpu"` because cuDNN's attention kernels are not deterministic.

**Ordering.** `build_feature_matrix`, the sequence tensorizer, and
`window_labels` all group by `window_id` with `sort=True`. That shared ordering
is what keeps scores aligned with labels across detectors — preserve it.

**Splits are by vessel, never by window.** `window_stride (16) < window_len
(32)`, so consecutive windows of one track share points; a window-level split
puts near-duplicates on both sides and leaks. Use
`eval.splits.train_test_split_by_vessel`.

**Supervised models need the held-out protocol.** Scoring a supervised detector
on its own training windows measures memorisation. `--transformer` and the
ablation move *all* detectors onto one held-out-by-vessel split together, so the
columns stay comparable.

## Evaluation gotchas

Per-attack metrics score each attack family **against genuine (clean) windows
only**, so one attack's difficulty isn't diluted by the others.

The default attack severities are **saturated** on the synthetic fleet — most
detectors hit ~1.00 PR-AUC there and the headline table cannot rank them. The
synthetic fleet is *perfectly* self-consistent (no position noise), so all
synthetic knees are optimistic. **Real AIS is where detectors separate:** on the
first real day, the default-severity gross attacks that saturate every
unsupervised detector on synthetic collapse to near chance for IsolationForest
(id-swap 0.24, drift 0.06), and only `kinematic_impossible` holds at 1.00. Real
sparsity and jitter bury everything short of a gross physics violation — unless
the detector is supervised (below).

## The detectors, and the practical claim

The ablation (`scripts/run_ablation.py`) runs a 2×2 over *representation*
(hand features vs learned sequence) × *supervision* (unsupervised vs
supervised) under one held-out-by-vessel split:

|                  | unsupervised       | supervised                |
|------------------|--------------------|---------------------------|
| hand features    | IsolationForest    | `LogisticFeatureDetector` |
| learned sequence | `ReconTransformer` | `TransformerDetector`     |

The two supervised cells share a **linear** head (sklearn logistic vs the
Transformer's linear `cls_head` on the pooled encoding). `--hybrid` adds a fifth
cell, `HybridDetector`: a logistic head over the 27 hand features ⊕ the
Transformer's mean-pooled embedding.

**The practical finding, on both synthetic and real data:** supervised training
on labelled tampering is what makes subtle-attack detection reliable, and a
**linear classifier on the 27 kinematic features** (`LogisticFeatureDetector`)
already captures most of it — cheap (sklearn, trains in seconds), no torch. The
Transformer adds a real edge only at the subtlest end, and on real data
specifically on `gradual_drift`, where per-point structure survives jitter the
window aggregates smooth away. Unsupervised, the reconstruction Transformer is
the weakest detector everywhere — see the negative result below. So when
reporting: the Transformer and Logistic are **supervised**; say so, and don't
call the Transformer "a better anomaly detector" — its edge is narrow and
supervised.

## Reporting results

Only cite metrics actually produced in the current session. The reconstruction
blind spot is a deliberate negative result kept on record: a reconstruction-only
sequence model is near-chance on `gradual_drift` because a uniform slow offset
reconstructs as easily as clean motion. It is the reason the Transformer has a
classification head; `ReconTransformerDetector` stays in the ablation as the
matched control that demonstrates it.

## Removed (do not resurrect without asking)

The severity-sweep / robustness harness, the streaming detection-latency metric,
and the standalone LSTM autoencoder were removed to keep the project focused on
the core detect-or-not task. Don't re-add references to `eval/robustness.py`,
`eval/latency.py`, `run_latency.py`, `LSTMAutoencoderDetector`, `--robustness`,
`--sweeps`, or `--lstm`.
