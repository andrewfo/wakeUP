"""Real-AIS ingest helper tests (Phase 1, learned-arm-on-real-data prerequisite).

Only ``run_milestone.py`` used to know how to load a real MarineCadastre CSV and
force the settings it needs; the ablation and latency runners could not touch
real data. That loading logic now lives in one library helper
(:func:`load_raw_fleet`) so every runner offers ``--real-csv`` through the same
call. These pin the two things that helper must get right: the forced real-AIS
settings (crop + gap split, respecting an explicit override) and the synthetic
default staying a true no-op so the recorded benchmark numbers are unaffected.
"""

import pandas as pd

from wakeUp.config import DataConfig
from wakeUp.data import apply_real_ais_settings, load_raw_fleet
from wakeUp.data.pipeline import REAL_AIS_MAX_GAP_S, SCHEMA


# --------------------------------------------------------------------------- #
# apply_real_ais_settings
# --------------------------------------------------------------------------- #
def test_forces_crop_and_default_gap_split():
    """A real download is not the study area and has real dropouts: both on."""
    cfg = DataConfig()
    assert cfg.crop_to_region is False and cfg.max_gap_s is None  # synthetic default
    out = apply_real_ais_settings(cfg)
    assert out is cfg  # mutates in place, returns for chaining
    assert cfg.crop_to_region is True
    assert cfg.max_gap_s == REAL_AIS_MAX_GAP_S


def test_respects_an_explicit_gap_split_override():
    """A deliberately set max_gap_s survives; only an unset (None) one is filled."""
    cfg = DataConfig(max_gap_s=120.0)
    apply_real_ais_settings(cfg)
    assert cfg.max_gap_s == 120.0
    assert cfg.crop_to_region is True


# --------------------------------------------------------------------------- #
# load_raw_fleet dispatch
# --------------------------------------------------------------------------- #
def test_synthetic_default_leaves_settings_untouched(small_cfg):
    """Without --real-csv the helper must not force crop/gap on — the recorded
    synthetic numbers depend on both staying off."""
    from dataclasses import replace

    cfg = replace(small_cfg)
    raw = load_raw_fleet(cfg, None)
    assert set(SCHEMA).issubset(raw.columns)
    assert cfg.crop_to_region is False
    assert cfg.max_gap_s is None


def test_real_csv_loads_and_forces_settings(tmp_path):
    """A real CSV routes through the MarineCadastre adapter and flips the flags."""
    csv = tmp_path / "mini_ais.csv"
    pd.DataFrame(
        {
            "MMSI": [1, 1, 2, 2],
            "BaseDateTime": [
                "2022-01-01T00:00:00",
                "2022-01-01T00:01:00",
                "2022-01-01T00:00:00",
                "2022-01-01T00:01:00",
            ],
            "LAT": [36.5, 36.6, 40.0, 40.1],
            "LON": [-74.0, -74.0, -74.0, -74.0],
            "SOG": [10.0, 10.0, 10.0, 10.0],
            "COG": [0.0, 0.0, 0.0, 0.0],
            "Heading": [0.0, 0.0, 0.0, 0.0],
        }
    ).to_csv(csv, index=False)

    cfg = DataConfig()
    raw = load_raw_fleet(cfg, csv)
    assert set(SCHEMA).issubset(raw.columns)
    assert raw["mmsi"].nunique() == 2  # settings applied at build time, not load
    assert cfg.crop_to_region is True
    assert cfg.max_gap_s == REAL_AIS_MAX_GAP_S
