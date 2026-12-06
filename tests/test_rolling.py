"""Rolling-origin support: config overrides, point-in-time universe, data screen, period grid."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from synthval import config, data

ROOT = Path(__file__).resolve().parents[1]


def _write_export(path: Path, prices: pd.DataFrame, volume: pd.DataFrame,
                  total_return: pd.DataFrame | None = None) -> None:
    """A small file in the Bloomberg layout of data/sp500_hist_1990_2026.csv."""
    fields = ["PX_LAST", "PX_VOLUME"] + (["TOT_RETURN_INDEX_GROSS_DVDS"] if total_return
                                         is not None else [])
    blocks = {"PX_LAST": prices, "PX_VOLUME": volume, "TOT_RETURN_INDEX_GROSS_DVDS": total_return}
    tick = list(prices.columns)
    width = 1 + len(tick) * len(fields)
    lines = [";".join(["Date de début", str(prices.index[0].date())] + [""] * (width - 2)),
             ";".join(["Date de fin", str(prices.index[-1].date())] + [""] * (width - 2)),
             ";".join(["Date"] + [t for t in tick for _ in fields]),
             ";".join([""] + fields * len(tick))]
    for d in prices.index:
        cells = []
        for t in tick:
            for f in fields:
                v = blocks[f].loc[d, t]
                cells.append("" if pd.isna(v) else repr(float(v)))
        lines.append(";".join([str(d.date())] + cells))
    path.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")


@pytest.fixture()
def small_export(tmp_path, monkeypatch):
    idx = pd.bdate_range("2000-01-03", periods=60)
    rng = np.random.default_rng(0)
    px = pd.DataFrame(100 * np.exp(np.cumsum(0.01 * rng.standard_normal((60, 5)), axis=0)),
                      index=idx, columns=["AAA", "BBB", "CCC", "DDD", "BRK-B"])
    px.loc[idx[:10], "CCC"] = np.nan              # listed late: not complete
    px.loc[idx[30], "DDD"] = px.loc[idx[29], "DDD"] * 3.5   # unadjusted action: |r| > 1
    vol = pd.DataFrame(1000.0, index=idx, columns=px.columns)
    vol.loc[idx[5:30], "BBB"] = 0.0               # 25 zero-volume days: stale quotes
    tr = px * 1.01
    f = tmp_path / "export.csv"
    _write_export(f, px, vol, tr)
    comp = tmp_path / "comp.csv"
    comp.write_text("date;ticker\n2000-01-31;AAA UN\n2000-01-31;BBB UW\n2000-01-31;CCC UN\n"
                    "2000-01-31;DDD UN\n2000-01-31;BRK/B UN\n2000-01-31;BRK/B US\n"
                    "2000-02-29;AAA UN\n", encoding="utf-8")
    lp, lv = data.load_prices, data.load_volume  # every call reads the small file
    monkeypatch.setattr(data, "load_prices", lambda path=None, field=None: lp(f, field))
    monkeypatch.setattr(data, "load_volume", lambda path=None: lv(f))
    monkeypatch.setattr(data, "index_members",
                        lambda date, path=comp: data.__dict__["_index_members_orig"](date, path))
    return f, comp, idx


data._index_members_orig = data.index_members  # the unpatched function, for the fixture


def test_period_from_env(monkeypatch):
    monkeypatch.setenv("SYNTHVAL_X", "2001-01-02, 2002-03-04")
    assert config._period_from_env("SYNTHVAL_X", ("a", "b")) == ("2001-01-02", "2002-03-04")
    monkeypatch.delenv("SYNTHVAL_X")
    assert config._period_from_env("SYNTHVAL_X", ("a", "b")) == ("a", "b")
    for bad in ("2002-01-01", "2002-01-01,2001-01-01", ",2001-01-01"):
        monkeypatch.setenv("SYNTHVAL_X", bad)
        with pytest.raises(ValueError):
            config._period_from_env("SYNTHVAL_X", ("a", "b"))


def test_defaults_unchanged():
    assert config.TRAIN == ("2018-01-02", "2022-12-30")
    assert config.TEST == ("2023-01-03", "2025-06-17")
    assert config.FULL == ("2018-01-02", "2025-06-17")
    assert config.PRICE_FIELD == "PX_LAST" and config.UNIVERSE_DATE is None
    assert config.data_config() == {}


def test_config_from_env(monkeypatch):
    monkeypatch.setenv("SYNTHVAL_TRAIN", "1990-07-01,1995-06-30")
    monkeypatch.setenv("SYNTHVAL_TEST", "1995-07-01,1997-12-31")
    monkeypatch.setenv("SYNTHVAL_PRICE_FIELD", "TOT_RETURN_INDEX_GROSS_DVDS")
    monkeypatch.setenv("SYNTHVAL_UNIVERSE_DATE", "1995-07-01")
    try:
        cfg = importlib.reload(config)
        assert cfg.FULL == ("1990-07-01", "1997-12-31")
        assert cfg.data_config() == {"PRICE_FIELD": "TOT_RETURN_INDEX_GROSS_DVDS",
                                     "UNIVERSE_DATE": "1995-07-01"}
        monkeypatch.setenv("SYNTHVAL_TEST", "1995-06-01,1997-12-31")  # overlaps TRAIN
        with pytest.raises(ValueError):
            importlib.reload(config)
    finally:
        for v in ("SYNTHVAL_TRAIN", "SYNTHVAL_TEST", "SYNTHVAL_PRICE_FIELD",
                  "SYNTHVAL_UNIVERSE_DATE"):
            monkeypatch.delenv(v, raising=False)
        importlib.reload(config)


def test_total_return_field(small_export):
    f, _, _ = small_export
    px = data.load_prices(field="PX_LAST")
    tr = data.load_prices(field="TOT_RETURN_INDEX_GROSS_DVDS")
    assert np.allclose(tr.to_numpy(), 1.01 * px.to_numpy(), equal_nan=True)
    with pytest.raises(ValueError):
        data.load_prices(field="PX_VOLUME")


def test_index_members(small_export):
    _, comp, _ = small_export
    assert data.index_members("2000-02-15", comp) == ["AAA", "BBB", "BRK-B", "CCC", "DDD"]
    assert data.index_members("2000-03-31", comp) == ["AAA"]
    with pytest.raises(ValueError):
        data.index_members("1999-12-31", comp)


def test_anomaly_screen(small_export):
    _, _, idx = small_export
    start, end = str(idx[0].date()), str(idx[-1].date())
    assert data.anomaly_screen(["AAA", "BBB", "DDD", "BRK-B"], start, end) == ["BBB", "DDD"]
    # outside the stale-quote and jump dates, nothing is flagged
    assert data.anomaly_screen(["BBB", "DDD"], str(idx[35].date()), end) == []


def test_point_in_time_panel(small_export, monkeypatch):
    _, _, idx = small_export
    monkeypatch.setattr(config, "FULL", (str(idx[1].date()), str(idx[-1].date())))
    monkeypatch.setattr(config, "UNIVERSE_DATE", "2000-02-15")
    # complete: AAA, BBB, DDD, BRK-B (CCC late); screened: BBB, DDD
    assert data.default_exclusions() == ["BBB", "DDD"]
    assert data.panel_tickers(None) == ["AAA", "BRK-B"]
    assert data.panel_tickers(None, exclude=()) == ["AAA", "BBB", "BRK-B", "DDD"]
    monkeypatch.setattr(config, "UNIVERSE_DATE", "2000-03-31")  # only AAA is a member
    assert data.panel_tickers(None) == ["AAA"]


def test_universe_needs_previous_price(small_export, monkeypatch):
    """A ticker whose first price is the first day of the period has no first return."""
    _, _, idx = small_export
    monkeypatch.setattr(config, "UNIVERSE_DATE", "2000-02-15")
    monkeypatch.setattr(config, "FULL", (str(idx[10].date()), str(idx[-1].date())))
    assert "CCC" not in data.panel_tickers(None, exclude=())   # first price on idx[10]
    monkeypatch.setattr(config, "FULL", (str(idx[11].date()), str(idx[-1].date())))
    assert "CCC" in data.panel_tickers(None, exclude=())


def test_rolling_periods():
    sys.path.insert(0, str(ROOT / "experiments"))
    import rolling
    ps = rolling.PERIODS
    assert len(ps) == 13 and ps[0]["id"] == "p01_1995H2" and ps[-1]["partial"]
    assert ps[11]["train"] == "2018-01-01,2022-12-31"           # the v2 split
    assert ps[11]["test"] == "2023-01-01,2025-06-30"
    for a, b in zip(ps, ps[1:]):
        assert a["test"].split(",")[1] < b["test"].split(",")[0]  # TEST periods do not overlap
    for p in ps:
        tr, te = p["train"].split(","), p["test"].split(",")
        assert tr[1] < te[0] and p["universe_date"] == te[0]
    assert rolling._holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
