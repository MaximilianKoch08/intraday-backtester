from datetime import datetime, timezone

import pandas as pd

from backtester.data import load_bars
from backtester.download import fetch_bars, save_bars


class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload, self.status_code = payload, status

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeSession:
    """Serves two pages of bars, like the Alpaca API does for long date ranges."""

    def __init__(self):
        self.calls = []
        bar = lambda t, p: {"t": t, "o": p, "h": p + 1, "l": p - 1, "c": p + 0.5, "v": 100}
        self.pages = [
            {"bars": [bar("2024-03-01T14:30:00Z", 10), bar("2024-03-01T14:45:00Z", 11)], "next_page_token": "abc"},
            {"bars": [bar("2024-03-01T15:00:00Z", 12)], "next_page_token": None},
        ]

    def get(self, url, headers, params, timeout):
        self.calls.append(dict(params))
        return FakeResponse(self.pages[len(self.calls) - 1])


def test_fetch_follows_pagination_and_uses_feed():
    session = FakeSession()
    start, end = datetime(2024, 3, 1, tzinfo=timezone.utc), datetime(2024, 3, 2, tzinfo=timezone.utc)
    df = fetch_bars("AAPL", start, end, feed="sip", session=session, key_id="k", secret="s", pause=0)
    assert len(df) == 3 and list(df.columns) == ["t", "Open", "High", "Low", "Close", "Volume"]
    assert session.calls[0]["feed"] == "sip" and session.calls[0]["timeframe"] == "15Min"
    assert session.calls[1]["page_token"] == "abc"


def test_saved_file_is_readable_by_the_loader(tmp_path):
    session = FakeSession()
    start, end = datetime(2024, 3, 1, tzinfo=timezone.utc), datetime(2024, 3, 2, tzinfo=timezone.utc)
    path = save_bars(fetch_bars("AAPL", start, end, session=session, key_id="k", secret="s", pause=0), "AAPL", tmp_path)
    assert path.name == "AAPL_15m_2024-03-01_2024-03-01.csv"
    bars = load_bars(path)
    assert bars.index[0] == pd.Timestamp("2024-03-01 09:30", tz="America/New_York")
