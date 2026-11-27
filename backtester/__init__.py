"""Time-of-day backtester, version 2.

The question: does a US stock move in a predictable direction during a given
15-minute slot of the trading day, by enough to trade after costs?

The modules, in the order the pipeline uses them:

    data             load 15-minute bars, turn them into one return per (day, stock, slot)
    stats            per-candidate statistics, trading costs, alpha and beta against the market
    multiple_testing corrections for having tested hundreds of candidates at once
    walkforward      choose slots on past data only, trade them on the next period, roll forward
    report           tables and charts
    run              command line entry point:  python -m backtester.run --data stock_data
    download         fetch bars from Alpaca (IEX or SIP feed)
"""

__version__ = "2.0.0"
