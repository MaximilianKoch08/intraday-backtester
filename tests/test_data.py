import numpy as np
import pandas as pd
import pytest

from backtester.data import SLOTS, build_return_panel, find_bar_files, market_panel
from conftest import synthetic_panel, write_bar_files


def test_26_regular_session_slots():
    assert len(SLOTS) == 26
    assert SLOTS[0] == "09:30" and SLOTS[-1] == "15:45"


def test_round_trip_through_csv_drops_premarket(tmp_path):
    panel = synthetic_panel(n_tickers=3, n_days=20)
    write_bar_files(panel, tmp_path, extra_hours=True)
    loaded, info = build_return_panel(tmp_path)
    assert info.n_days == 20
    assert list(loaded.columns.get_level_values("slot").unique()) == SLOTS   # 08:00 bars gone
    np.testing.assert_allclose(loaded.to_numpy(), panel.to_numpy(), atol=1e-12)


def test_bad_prints_are_removed(tmp_path):
    panel = synthetic_panel(n_tickers=2, n_days=10)
    panel.loc[panel.index[3], ("T0", "10:00")] = 0.40          # a 40% move in 15 minutes
    write_bar_files(panel, tmp_path, extra_hours=False)
    loaded, info = build_return_panel(tmp_path)
    assert np.isnan(loaded.loc[panel.index[3], ("T0", "10:00")])
    assert info.bad_prints_removed["T0"] == 1


def test_latest_file_wins(tmp_path):
    for name in ("AAA_15m_2020-01-01_2021-01-01.csv", "AAA_15m_2020-01-01_2022-01-01.csv", "notes.csv"):
        (tmp_path / name).write_text("t,Open,Close\n")
    files = find_bar_files(tmp_path)
    assert files["AAA"].name.endswith("2022-01-01.csv") and len(files) == 1


def test_leave_one_out_market_excludes_own_stock():
    panel = synthetic_panel(n_tickers=4, n_days=5)
    stocks, market, desc = market_panel(panel, benchmark=None)
    day, slot = panel.index[2], "11:15"
    others = [panel.loc[day, (t, slot)] for t in ("T1", "T2", "T3")]
    assert market.loc[day, ("T0", slot)] == pytest.approx(np.mean(others))
    assert "other 3 stocks" in desc


def test_benchmark_is_used_and_removed_from_stocks():
    panel = synthetic_panel(n_tickers=3, n_days=5)
    panel = panel.rename(columns={"T2": "SPY"}, level="ticker")
    stocks, market, _ = market_panel(panel, benchmark="SPY")
    assert "SPY" not in stocks.columns.get_level_values("ticker")
    pd.testing.assert_series_equal(market[("T0", "10:30")], panel[("SPY", "10:30")], check_names=False)
