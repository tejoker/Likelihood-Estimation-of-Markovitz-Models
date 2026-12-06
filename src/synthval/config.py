"""Project-wide constants: paths, sample split, seeds and defaults."""
from __future__ import annotations

import os
from pathlib import Path

ROOT: Path = Path(__file__).resolve().parents[2]


def _dir_from_env(var: str, default: Path) -> Path:
    """``$var`` (absolute, or relative to ``ROOT``) if set, else ``default``."""
    v = os.environ.get(var)
    if not v:
        return default
    p = Path(v)
    return p if p.is_absolute() else ROOT / p


def _period_from_env(var: str, default: tuple[str, str]) -> tuple[str, str]:
    """``$var`` as ``"YYYY-MM-DD,YYYY-MM-DD"`` (inclusive bounds) if set, else ``default``."""
    v = os.environ.get(var)
    if not v:
        return default
    parts = [s.strip() for s in v.split(",")]
    if len(parts) != 2 or not all(parts) or parts[0] > parts[1]:
        raise ValueError(f"{var} must be 'start,end' with start <= end, got {v!r}")
    return parts[0], parts[1]


# Data. The defaults are the v1/v2 file (503 stocks of June 2025, 2018-01-02 to 2025-06-16).
# The rolling-origin runs (experiments/rolling.py, PROTOCOL_v2 amendment A3) point the variables
# below at the extended export (every S&P 500 member since 1990) and at one period at a time.
DATA_CSV: Path = _dir_from_env("SYNTHVAL_DATA_CSV", ROOT / "data" / "sp500_price_volume.csv")
#: Price field used for returns: ``PX_LAST`` (default) or ``TOT_RETURN_INDEX_GROSS_DVDS``.
PRICE_FIELD: str = os.environ.get("SYNTHVAL_PRICE_FIELD") or "PX_LAST"
#: Month-end index composition (``date;ticker``, Bloomberg tickers such as ``AAPL UW``).
COMPOSITION_CSV: Path = _dir_from_env("SYNTHVAL_COMPOSITION_CSV",
                                      ROOT / "data" / "spx_composition_monthly.csv")
#: Point-in-time universe date (``YYYY-MM-DD``). When set, the universe is restricted to the index
#: members at the last month-end on or before this date, and the data-error screen of
#: ``data.quality_report`` is applied over ``FULL`` instead of the fixed ``data.DATA_ANOMALIES``.
UNIVERSE_DATE: str | None = os.environ.get("SYNTHVAL_UNIVERSE_DATE") or None


# Output directories. A second protocol version (e.g. the GPU v2 runs, experiments/v2.py) sets
# SYNTHVAL_RESULTS_DIR / SYNTHVAL_FIG_DIR / SYNTHVAL_TAB_DIR so it never overwrites v1 outputs.
RESULTS_DIR: Path = _dir_from_env("SYNTHVAL_RESULTS_DIR", ROOT / "results")
FIG_DIR: Path = _dir_from_env("SYNTHVAL_FIG_DIR", ROOT / "paper" / "figures")
TAB_DIR: Path = _dir_from_env("SYNTHVAL_TAB_DIR", ROOT / "paper" / "tables")

# Sample split: calibration ("real past") and evaluation ("real new"). Overridable per run with
# SYNTHVAL_TRAIN / SYNTHVAL_TEST ("start,end"); FULL always spans TRAIN start to TEST end.
TRAIN = _period_from_env("SYNTHVAL_TRAIN", ("2018-01-02", "2022-12-30"))
TEST = _period_from_env("SYNTHVAL_TEST", ("2023-01-03", "2025-06-17"))
if TRAIN[1] >= TEST[0]:
    raise ValueError(f"TRAIN {TRAIN} must end before TEST {TEST} starts")
FULL = (TRAIN[0], TEST[1])

# Main panel of tickers for univariate experiments.
N_PANEL = 100
PANEL_SEED = 20251114

# Testing defaults.
WINDOW_L = 20
ALPHA = 0.05
N_PERM = 1000
TRADING_DAYS = 252


def n_workers() -> int:
    """Number of worker processes for experiments (env ``SYNTHVAL_WORKERS``, default 4)."""
    try:
        return max(1, int(os.environ.get("SYNTHVAL_WORKERS", "4")))
    except ValueError:
        return 4


def data_config() -> dict[str, str | None]:
    """The data settings that differ from the v1/v2 defaults (empty for the v2 runs).

    Added to ``pipeline.pipeline_config`` and therefore to every checkpoint key that includes it,
    so runs on another file, price field or point-in-time universe never share checkpoints with
    the default runs, while the v2 keys stay unchanged.
    """
    out: dict[str, str | None] = {}
    if DATA_CSV != ROOT / "data" / "sp500_price_volume.csv":
        out["DATA_CSV"] = DATA_CSV.name
    if PRICE_FIELD != "PX_LAST":
        out["PRICE_FIELD"] = PRICE_FIELD
    if UNIVERSE_DATE is not None:
        out["UNIVERSE_DATE"] = UNIVERSE_DATE
    return out
