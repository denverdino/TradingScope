from __future__ import annotations

from datetime import date, timedelta

import pytest

from tradingscope.agents.evaluation.market_outcome import (
    AssessmentStatus,
    MarketBar,
    MarketWindow,
    assess_trade,
    assess_trade_in_window,
    parse_market_bars,
)
from tradingscope.agents.evaluation.models import AnalysisRecord


def _record(**overrides: object) -> AnalysisRecord:
    values: dict[str, object] = {
        "analysis_date": "2026-01-15",
        "direction": "bullish",
        "trade_intent": "hold",
    }
    values.update(overrides)
    return AnalysisRecord(**values)  # type: ignore[arg-type]


def _market_csv() -> str:
    rows = ["Timestamp,OPEN,High,low,CLOSE"]
    rows.append("2025-12-31,100,101,99,100")
    for day in range(1, 14):
        rows.append(f"2026-01-{day:02d},100,101,99,100")
    # Gap from the previous 100 close makes this true range 11, not 2.
    rows.append("2026-01-14,110,111,109,110")
    # Analysis-day and future ranges must never enter the ATR calculation.
    rows.extend(
        [
            "2026-01-15,110,1000,1,113",
            "2026-01-16,113,1000,1,114",
            "2026-01-17,114,115,113,115",
            "2026-01-18,115,116,114,116",
            "2026-01-19,116,117,115,117",
            "2026-01-20,117,118,116,118",
        ]
    )
    return "\n".join(reversed(rows[1:])) + "\n" + rows[0]


def _constant_atr_bars(future_close: float, future_count: int = 5) -> list[MarketBar]:
    start = date(2025, 12, 31)
    bars = [MarketBar(start + timedelta(days=index), 100.0, 101.0, 99.0, 100.0) for index in range(15)]
    bars.extend(
        MarketBar(
            date(2026, 1, 15) + timedelta(days=index),
            100.0,
            max(101.0, future_close),
            min(99.0, future_close),
            future_close,
        )
        for index in range(future_count)
    )
    return bars


def _execution_bars(future_ohlc: list[tuple[float, float, float, float]]) -> list[MarketBar]:
    bars = _constant_atr_bars(100.0, future_count=0)
    bars.extend(MarketBar(date(2026, 1, 15) + timedelta(days=index), *ohlc) for index, ohlc in enumerate(future_ohlc))
    return bars


def _position_window(bars: list[MarketBar], horizon: int) -> MarketWindow:
    """Use the known 2% daily ATR of the constant-price synthetic fixtures."""
    horizon_bars = tuple(bars[15 : 15 + horizon])
    assert len(horizon_bars) == horizon
    return MarketWindow(reference_bar=bars[14], daily_atr_pct=0.02, horizon_bars=horizon_bars)


@pytest.mark.parametrize("date_header", ["Timestamp", "trade_date"])
def test_parse_market_bars_accepts_case_insensitive_ohlc_and_sorts_dates(date_header: str) -> None:
    csv_lines = _market_csv().splitlines()
    csv_text = "\n".join([csv_lines[-1].replace("Timestamp", date_header), *csv_lines[:-1]])

    bars = parse_market_bars(csv_text)

    assert len(bars) == 21
    assert bars[0].session_date.isoformat() == "2025-12-31"
    assert bars[-1].session_date.isoformat() == "2026-01-20"
    assert bars[14].open == 110.0
    assert bars[14].high == 111.0
    assert bars[14].low == 109.0
    assert bars[14].close == 110.0


@pytest.mark.parametrize("bad_price", ["0", "-1", "nan", "inf"])
def test_parse_market_bars_rejects_non_positive_or_non_finite_prices(bad_price: str) -> None:
    csv_text = f"timestamp,open,high,low,close\n2026-01-01,100,101,99,{bad_price}"

    with pytest.raises(ValueError, match="price"):
        parse_market_bars(csv_text)


def test_parse_market_bars_rejects_duplicate_dates() -> None:
    csv_text = "\n".join(
        [
            "timestamp,open,high,low,close",
            "2026-01-01,100,101,99,100",
            "2026-01-01,101,102,100,101",
        ]
    )

    with pytest.raises(ValueError, match="duplicate"):
        parse_market_bars(csv_text)


def test_parse_market_bars_skips_vendor_row_when_all_ohlc_values_are_missing() -> None:
    csv_text = "\n".join(
        [
            "Date,Open,High,Low,Close,Volume,Dividends,Stock Splits",
            "2026-07-23,115.76,116.41,113.1,114.06,8500200,0.0,0.0",
            "2026-07-24,,,,,6586066,0.0,0.0",
        ]
    )

    bars = parse_market_bars(csv_text)

    assert [bar.session_date.isoformat() for bar in bars] == ["2026-07-23"]


def test_parse_market_bars_rejects_partially_missing_ohlc_values() -> None:
    csv_text = "\n".join(
        [
            "Date,Open,High,Low,Close,Volume",
            "2026-07-23,115.76,116.41,,114.06,8500200",
        ]
    )

    with pytest.raises(ValueError, match="invalid market bar"):
        parse_market_bars(csv_text)


def test_atr_uses_true_range_from_only_fourteen_pre_analysis_bars() -> None:
    csv_lines = _market_csv().splitlines()
    bars = parse_market_bars("\n".join([csv_lines[-1], *csv_lines[:-1]]))

    assessment = assess_trade(_record(), bars, horizon_days=1)

    assert assessment is not None
    assert assessment.daily_atr_pct == pytest.approx((11.0 + 13 * 2.0) / 14 / 110.0)
    assert assessment.underlying_return == pytest.approx(3.0 / 110.0)
    assert assessment.status is AssessmentStatus.CORRECT


def test_preopen_record_uses_previous_close_and_current_session_as_horizon_one() -> None:
    assessment = assess_trade(
        _record(analysis_date="2026-01-15"),
        _constant_atr_bars(103.0, future_count=1),
        horizon_days=1,
    )

    assert assessment is not None
    assert assessment.underlying_return == pytest.approx(0.03)


def test_weekend_record_uses_friday_close_and_monday_as_horizon_one() -> None:
    friday = date(2026, 1, 23)
    history = [MarketBar(friday - timedelta(days=14 - index), 100.0, 101.0, 99.0, 100.0) for index in range(15)]
    monday = MarketBar(date(2026, 1, 26), 100.0, 104.0, 99.0, 103.0)

    assessment = assess_trade(
        _record(analysis_date="2026-01-24"),
        [*history, monday],
        horizon_days=1,
    )

    assert assessment is not None
    assert assessment.horizon_days == 1
    assert assessment.underlying_return == pytest.approx(0.03)


def test_holiday_weekend_record_uses_friday_close_and_tuesday_as_horizon_one() -> None:
    friday = date(2026, 1, 16)
    history = [MarketBar(friday - timedelta(days=14 - index), 100.0, 101.0, 99.0, 100.0) for index in range(15)]
    # Monday, January 19 is the US market's Martin Luther King Jr. Day holiday.
    tuesday = MarketBar(date(2026, 1, 20), 100.0, 104.0, 99.0, 103.0)

    assessment = assess_trade(
        _record(analysis_date="2026-01-17"),
        [*history, tuesday],
        horizon_days=1,
    )

    assert assessment is not None
    assert assessment.horizon_days == 1
    assert assessment.underlying_return == pytest.approx(0.03)


def test_horizon_one_is_available_as_soon_as_first_evaluation_session_exists() -> None:
    assert assess_trade(_record(), _constant_atr_bars(103.0, future_count=0), horizon_days=1) is None
    assert assess_trade(_record(), _constant_atr_bars(103.0, future_count=1), horizon_days=1) is not None


def test_daily_atr_pct_is_daily_range_without_multi_session_scaling() -> None:
    assessment = assess_trade(_record(), _constant_atr_bars(103.0), horizon_days=1)

    assert assessment is not None
    assert assessment.daily_atr_pct == pytest.approx(0.02)


def test_atr_uses_previous_close_before_the_fourteen_range_window() -> None:
    bars = [MarketBar(date(2025, 12, 31), 100.0, 101.0, 99.0, 100.0)]
    bars.append(MarketBar(date(2026, 1, 1), 110.0, 111.0, 109.0, 110.0))
    bars.extend(MarketBar(date(2026, 1, 1) + timedelta(days=index), 110.0, 111.0, 109.0, 110.0) for index in range(1, 14))
    bars.extend(
        [
            MarketBar(date(2026, 1, 15), 110.0, 111.0, 109.0, 110.0),
            MarketBar(date(2026, 1, 16), 110.0, 114.0, 109.0, 113.0),
        ]
    )

    assessment = assess_trade(_record(), bars, horizon_days=1)

    assert assessment is not None
    assert assessment.daily_atr_pct == pytest.approx((11.0 + 13 * 2.0) / 14 / 110.0)


def test_atr_assessment_requires_previous_close_plus_fourteen_ranges() -> None:
    bars = [MarketBar(date(2026, 1, 1) + timedelta(days=index), 100.0, 101.0, 99.0, 100.0) for index in range(14)]
    bars.extend(
        [
            MarketBar(date(2026, 1, 15), 100.0, 101.0, 99.0, 100.0),
            MarketBar(date(2026, 1, 16), 100.0, 104.0, 99.0, 103.0),
        ]
    )

    assert assess_trade(_record(), bars, horizon_days=1) is None


@pytest.mark.parametrize("invalid_horizon", [True, False, 1.0, 3.0, 5.0, 0, 2, 4, -1])
def test_assess_trade_rejects_non_exact_supported_horizons(invalid_horizon: object) -> None:
    with pytest.raises(ValueError, match=r"allowed horizons are 1\."):
        assess_trade(
            _record(),
            _constant_atr_bars(103.0),
            horizon_days=invalid_horizon,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("horizon", [3, 5])
def test_assess_trade_rejects_multi_session_evaluation_horizons(horizon: int) -> None:
    with pytest.raises(ValueError, match=r"allowed horizons are 1\."):
        assess_trade(_record(), _constant_atr_bars(103.0), horizon_days=horizon)


@pytest.mark.parametrize("trade_intent", ["hold", "open_long", "open_short", "reduce_long", "close_long", "cover_short"])
def test_horizon_one_assessment_is_independent_of_later_bars(trade_intent: str) -> None:
    record = _record(
        direction="bearish" if trade_intent in {"open_short", "cover_short"} else "bullish",
        trade_intent=trade_intent,
        execution_price=100.0,
        target_price=80.0 if trade_intent == "open_short" else 120.0,
        stop_loss=120.0 if trade_intent == "open_short" else 80.0,
        time_stop_days=5,
        position_advice="light",
    )
    first_session_bars = _execution_bars([(100.0, 104.0, 98.0, 103.0)])
    later_bars = [
        MarketBar(date(2026, 1, 16), 130.0, 132.0, 129.0, 131.0),
        MarketBar(date(2026, 1, 20), 70.0, 72.0, 69.0, 71.0),
        MarketBar(date(2026, 1, 21), 100.0, 101.0, 99.0, 100.0),
        MarketBar(date(2026, 1, 22), 100.0, 101.0, 99.0, 100.0),
    ]

    first_session = assess_trade(record, first_session_bars, horizon_days=1)
    with_later_sessions = assess_trade(record, [*first_session_bars, *later_bars], horizon_days=1)

    assert first_session is not None
    assert first_session.horizon_days == 1
    assert first_session.underlying_return == pytest.approx(0.03)
    assert first_session.daily_atr_pct == pytest.approx(0.02)
    assert with_later_sessions == first_session


@pytest.mark.parametrize("time_stop_days", [3, 5])
@pytest.mark.parametrize("trade_intent", ["open_long", "open_short", "reduce_long"])
def test_horizon_one_values_overnight_holdings_without_forcing_time_stop(trade_intent: str, time_stop_days: int) -> None:
    assessment = assess_trade(
        _record(
            direction="bearish" if trade_intent == "open_short" else "bullish",
            trade_intent=trade_intent,
            execution_price=100.0,
            target_price=80.0 if trade_intent == "open_short" else 120.0,
            stop_loss=120.0 if trade_intent == "open_short" else 80.0,
            time_stop_days=time_stop_days,
            position_advice="light",
        ),
        _execution_bars([(100.0, 104.0, 98.0, 103.0)]),
        horizon_days=1,
    )

    assert assessment is not None
    assert assessment.filled is True
    assert assessment.horizon_days == 1
    assert assessment.underlying_return == pytest.approx(0.03)
    if trade_intent == "reduce_long":
        assert assessment.exit_reason == "execution"
        assert assessment.strategy_return == pytest.approx(-0.03)
        assert assessment.residual_exit_reason == "horizon"
        assert assessment.residual_exit_date == "2026-01-15"
        assert assessment.residual_exit_price == 103.0
        assert any("valuation, not an exit" in item for item in assessment.limitations)
        assert any("beyond the evaluation horizon" in item for item in assessment.limitations)
    else:
        assert assessment.exit_reason == "horizon"
        assert assessment.strategy_return == pytest.approx(-0.03 if trade_intent == "open_short" else 0.03)


@pytest.mark.parametrize(
    ("direction", "future_close", "expected"),
    [
        ("bullish", 103.0, AssessmentStatus.CORRECT),
        ("bullish", 97.0, AssessmentStatus.INCORRECT),
        ("bearish", 97.0, AssessmentStatus.CORRECT),
        ("bearish", 103.0, AssessmentStatus.INCORRECT),
    ],
)
def test_direction_matches_close_to_close_move(
    direction: str,
    future_close: float,
    expected: AssessmentStatus,
) -> None:
    assessment = assess_trade(
        _record(direction=direction),
        _constant_atr_bars(future_close),
        horizon_days=1,
    )

    assert assessment is not None
    assert assessment.status is expected


@pytest.mark.parametrize(
    ("direction", "future_close"),
    [
        ("bullish", 99.0),
        ("bullish", 98.0),
        ("bearish", 101.0),
        ("bearish", 102.0),
    ],
)
def test_wrong_direction_inside_or_at_atr_boundary_counts_as_incorrect(
    direction: str,
    future_close: float,
) -> None:
    assessment = assess_trade(
        _record(direction=direction),
        _constant_atr_bars(future_close),
        horizon_days=1,
    )

    assert assessment is not None
    assert assessment.status is AssessmentStatus.INCORRECT


@pytest.mark.parametrize("future_close", [97.0, 98.0, 100.0, 102.0, 103.0])
def test_neutral_abstains_regardless_of_outcome(future_close: float) -> None:
    assessment = assess_trade(
        _record(direction="neutral"),
        _constant_atr_bars(future_close),
        horizon_days=1,
    )

    assert assessment is not None
    assert assessment.status is AssessmentStatus.ABSTAINED


@pytest.mark.parametrize(
    "bars",
    [
        _constant_atr_bars(103.0)[1:],
        _constant_atr_bars(103.0)[:14],
        _constant_atr_bars(103.0, future_count=0),
    ],
)
def test_direction_assessment_requires_base_history_and_next_session(
    bars: list[MarketBar],
) -> None:
    assert assess_trade(_record(), bars, horizon_days=1) is None


@pytest.mark.parametrize(
    ("record", "bars", "expected_entry"),
    [
        (
            _record(
                direction="bullish",
                trade_intent="open_long",
                execution_price=100.0,
                execution_price_low=99.0,
                execution_price_high=101.0,
                target_price=110.0,
                stop_loss=90.0,
                time_stop_days=3,
            ),
            _execution_bars(
                [
                    (103.0, 104.0, 102.0, 103.0),
                    (102.0, 102.5, 100.5, 101.0),
                    (101.0, 102.0, 100.0, 101.0),
                ]
            ),
            100.5,
        ),
        (
            _record(
                direction="bearish",
                trade_intent="open_short",
                execution_price=101.0,
                execution_price_low=100.0,
                execution_price_high=102.0,
                target_price=90.0,
                stop_loss=110.0,
                time_stop_days=3,
            ),
            _execution_bars(
                [
                    (97.0, 99.0, 96.0, 98.0),
                    (99.0, 100.5, 98.0, 100.0),
                    (100.0, 101.0, 99.0, 100.0),
                ]
            ),
            100.5,
        ),
    ],
)
def test_open_trade_uses_first_fill_and_clamps_representative_price(
    record: AnalysisRecord,
    bars: list[MarketBar],
    expected_entry: float,
) -> None:
    assessment = assess_trade_in_window(record, _position_window(bars, horizon=3))

    assert assessment is not None
    assert assessment.filled is True
    assert assessment.fill_price == expected_entry


@pytest.mark.parametrize("trade_intent", ["open_long", "open_short"])
def test_open_trade_range_never_touched_is_not_filled(trade_intent: str) -> None:
    is_long = trade_intent == "open_long"
    assessment = assess_trade_in_window(
        _record(
            direction="bullish" if is_long else "bearish",
            trade_intent=trade_intent,
            execution_price=90.5,
            execution_price_low=90.0,
            execution_price_high=91.0,
            target_price=110.0 if is_long else 80.0,
            stop_loss=80.0 if is_long else 110.0,
            time_stop_days=3,
        ),
        _position_window(_execution_bars([(100.0, 102.0, 98.0, 100.0)] * 3), horizon=3),
    )

    assert assessment is not None
    assert assessment.status is AssessmentStatus.NOT_FILLED
    assert assessment.filled is False
    assert assessment.fill_price is None
    assert assessment.exit_reason == "not_filled"
    assert assessment.strategy_return is None


def test_open_trade_does_not_fill_after_time_stop_deadline() -> None:
    assessment = assess_trade_in_window(
        _record(
            trade_intent="open_long",
            execution_price=100.0,
            execution_price_low=99.0,
            execution_price_high=101.0,
            target_price=120.0,
            stop_loss=80.0,
            time_stop_days=2,
        ),
        _position_window(
            _execution_bars(
                [
                    (103.0, 104.0, 102.0, 103.0),
                    (102.0, 103.0, 101.5, 102.0),
                    (100.0, 101.0, 99.0, 100.0),
                ]
            ),
            horizon=3,
        ),
    )

    assert assessment is not None
    assert assessment.status is AssessmentStatus.NOT_FILLED
    assert assessment.filled is False
    assert assessment.fill_price is None
    assert assessment.exit_reason == "not_filled"
    assert assessment.strategy_return is None


@pytest.mark.parametrize(
    ("high", "low", "expected_reason", "expected_return", "expected_status"),
    [
        (103.0, 98.0, "target", 0.03, AssessmentStatus.CORRECT),
        (102.0, 97.0, "stop_loss", -0.03, AssessmentStatus.INCORRECT),
        (103.0, 97.0, "intraday_order_unknown", None, AssessmentStatus.INCONCLUSIVE),
    ],
)
def test_open_long_target_stop_and_unknown_exit_order(
    high: float,
    low: float,
    expected_reason: str,
    expected_return: float | None,
    expected_status: AssessmentStatus,
) -> None:
    assessment = assess_trade(
        _record(
            trade_intent="open_long",
            execution_price=100.0,
            execution_price_low=99.0,
            execution_price_high=101.0,
            target_price=103.0,
            stop_loss=97.0,
            time_stop_days=1,
        ),
        _execution_bars([(100.0, high, low, 100.0)]),
        horizon_days=1,
    )

    assert assessment is not None
    assert assessment.exit_reason == expected_reason
    assert assessment.strategy_return == pytest.approx(expected_return)
    assert assessment.status is expected_status


@pytest.mark.parametrize(
    ("high", "low", "expected_reason", "expected_return", "expected_status"),
    [
        (102.0, 97.0, "target", 0.03, AssessmentStatus.CORRECT),
        (103.0, 98.0, "stop_loss", -0.03, AssessmentStatus.INCORRECT),
        (103.0, 97.0, "intraday_order_unknown", None, AssessmentStatus.INCONCLUSIVE),
    ],
)
def test_open_short_target_stop_and_unknown_exit_order(
    high: float,
    low: float,
    expected_reason: str,
    expected_return: float | None,
    expected_status: AssessmentStatus,
) -> None:
    assessment = assess_trade(
        _record(
            direction="bearish",
            trade_intent="open_short",
            execution_price=100.0,
            execution_price_low=99.0,
            execution_price_high=101.0,
            target_price=97.0,
            stop_loss=103.0,
            time_stop_days=1,
        ),
        _execution_bars([(100.0, high, low, 100.0)]),
        horizon_days=1,
    )

    assert assessment is not None
    assert assessment.exit_reason == expected_reason
    assert assessment.strategy_return == pytest.approx(expected_return)
    assert assessment.status is expected_status


@pytest.mark.parametrize(
    ("intent", "target", "stop", "gap_bar", "expected_reason", "expected_return"),
    [
        ("open_long", 103.0, 97.0, (90.0, 92.0, 88.0, 91.0), "stop_loss", -0.10),
        ("open_long", 103.0, 97.0, (108.0, 110.0, 107.0, 109.0), "target", 0.08),
        ("open_short", 97.0, 103.0, (110.0, 112.0, 108.0, 111.0), "stop_loss", -0.10),
        ("open_short", 97.0, 103.0, (92.0, 93.0, 90.0, 91.0), "target", 0.08),
    ],
)
def test_gap_through_exit_level_fills_at_the_open(
    intent: str,
    target: float,
    stop: float,
    gap_bar: tuple[float, float, float, float],
    expected_reason: str,
    expected_return: float,
) -> None:
    assessment = assess_trade_in_window(
        _record(
            direction="bullish" if intent == "open_long" else "bearish",
            trade_intent=intent,
            execution_price=100.0,
            target_price=target,
            stop_loss=stop,
        ),
        _position_window(_execution_bars([(100.0, 101.0, 99.0, 100.0), gap_bar, gap_bar]), horizon=3),
    )

    assert assessment is not None
    assert assessment.exit_reason == expected_reason
    assert assessment.strategy_return == pytest.approx(expected_return)


def test_residual_long_stop_gap_exits_at_the_open() -> None:
    assessment = assess_trade_in_window(
        _record(
            trade_intent="reduce_long",
            execution_price=100.0,
            stop_loss=97.0,
            position_advice="light",
            time_stop_days=3,
        ),
        _position_window(
            _execution_bars([(100.0, 101.0, 99.0, 100.0), (90.0, 92.0, 88.0, 91.0), (91.0, 92.0, 90.0, 91.0)]),
            horizon=3,
        ),
    )

    assert assessment is not None
    assert assessment.residual_exit_reason == "stop_loss"
    assert assessment.residual_exit_price == pytest.approx(90.0)


def test_open_trade_time_stop_uses_configured_future_session_close() -> None:
    assessment = assess_trade_in_window(
        _record(
            trade_intent="open_long",
            execution_price=100.0,
            execution_price_low=99.0,
            execution_price_high=101.0,
            target_price=120.0,
            stop_loss=80.0,
            time_stop_days=3,
        ),
        _position_window(
            _execution_bars(
                [
                    (100.0, 101.0, 99.0, 100.0),
                    (101.0, 103.0, 100.0, 102.0),
                    (102.0, 106.0, 101.0, 105.0),
                    (105.0, 111.0, 104.0, 110.0),
                    (110.0, 116.0, 109.0, 115.0),
                ]
            ),
            horizon=5,
        ),
    )

    assert assessment is not None
    assert assessment.exit_reason == "time_stop"
    assert assessment.strategy_return == pytest.approx(0.05)
    assert assessment.status is AssessmentStatus.CORRECT


@pytest.mark.parametrize("trade_intent", ["reduce_long", "close_long"])
@pytest.mark.parametrize("direction", ["bullish", "neutral", "bearish"])
@pytest.mark.parametrize(
    ("horizon_close", "expected_status"),
    [(90.0, AssessmentStatus.CORRECT), (110.0, AssessmentStatus.INCORRECT)],
)
def test_long_exit_measures_avoided_loss_or_opportunity_cost(
    trade_intent: str,
    direction: str,
    horizon_close: float,
    expected_status: AssessmentStatus,
) -> None:
    assessment = assess_trade(
        _record(
            trade_intent=trade_intent,
            direction=direction,
            execution_price=101.0,
            execution_price_low=100.0,
            execution_price_high=102.0,
        ),
        _execution_bars([(100.0, 100.5, 99.0, horizon_close)]),
        horizon_days=1,
    )

    assert assessment is not None
    assert assessment.filled is True
    assert assessment.fill_price == 100.5
    assert assessment.exit_reason == "execution"
    assert assessment.strategy_return == pytest.approx((100.5 - horizon_close) / 100.5)
    assert assessment.status is expected_status


def test_reduce_long_can_fill_after_residual_position_time_stop() -> None:
    assessment = assess_trade_in_window(
        _record(
            trade_intent="reduce_long",
            position_advice="light",
            execution_price=105.0,
            execution_price_low=104.0,
            execution_price_high=106.0,
            time_stop_days=3,
        ),
        _position_window(
            _execution_bars(
                [
                    (100.0, 101.0, 99.0, 100.0),
                    (100.0, 101.0, 99.0, 100.0),
                    (100.0, 101.0, 99.0, 100.0),
                    (104.0, 106.0, 103.0, 105.0),
                    (90.0, 91.0, 89.0, 90.0),
                ]
            ),
            horizon=5,
        ),
    )

    assert assessment is not None
    assert assessment.filled is True
    assert assessment.fill_price == 105.0
    assert assessment.residual_exit_reason is None
    assert assessment.residual_exit_date is None
    assert assessment.residual_exit_price is None
    assert any("after the time-stop deadline" in limitation for limitation in assessment.limitations)


@pytest.mark.parametrize(
    ("horizon", "reason", "exit_date", "exit_price", "relative_return"),
    [
        (1, "horizon", "2026-01-15", 98.0, 0.02),
        (3, "time_stop", "2026-01-20", 94.0, 0.06),
        (5, "time_stop", "2026-01-20", 94.0, 0.20),
    ],
)
def test_reduce_long_separates_residual_exit_from_sold_portion_performance(
    horizon: int, reason: str, exit_date: str, exit_price: float, relative_return: float
) -> None:
    bars = _execution_bars([(100.0, 101.0, 97.0, 98.0), (98.0, 99.0, 95.0, 96.0), (96.0, 97.0, 93.0, 94.0), (94.0, 95.0, 89.0, 90.0), (90.0, 91.0, 79.0, 80.0)])
    # Observed sessions cross a weekend and the January 19 US market holiday.
    bars[-3:] = [MarketBar(date(2026, 1, day), bar.open, bar.high, bar.low, bar.close) for day, bar in zip((20, 21, 22), bars[-3:], strict=True)]
    assessment = assess_trade_in_window(
        _record(trade_intent="reduce_long", position_advice="light", execution_price=100.0, time_stop_days=3),
        _position_window(bars, horizon=horizon),
    )

    assert assessment is not None
    assert assessment.exit_reason == "execution"
    assert assessment.strategy_return_basis == "exit_relative_performance"
    assert assessment.strategy_return == pytest.approx(relative_return)
    assert assessment.residual_exit_reason == reason
    assert assessment.residual_exit_date == exit_date
    assert assessment.residual_exit_price == exit_price
    assert any("quantity" in item and "cost basis" in item for item in assessment.limitations)
    assert any("actual execution" in item for item in assessment.limitations)
    if horizon == 1:
        assert any("beyond the evaluation horizon" in item for item in assessment.limitations)


@pytest.mark.parametrize("time_stop_days", [1, 3, 5])
def test_reduce_long_time_stop_uses_deadline_not_fill_day(time_stop_days: int) -> None:
    bars = _execution_bars([(100.0, 101.0, 99.0, 100.0)] * (time_stop_days - 1) + [(105.0, 107.0, 104.0, 106.0)] * (6 - time_stop_days))
    assessment = assess_trade_in_window(
        _record(trade_intent="reduce_long", execution_price=105.0, time_stop_days=time_stop_days),
        _position_window(bars, horizon=5),
    )

    assert assessment is not None
    assert assessment.residual_exit_reason == "time_stop"
    assert assessment.residual_exit_date == (date(2026, 1, 14) + timedelta(days=time_stop_days)).isoformat()
    assert assessment.residual_exit_price == 106.0


@pytest.mark.parametrize("horizon", [1, 3, 5])
@pytest.mark.parametrize("execution_price", [None, 120.0])
def test_unfilled_reduction_does_not_create_a_residual_position_exit(horizon: int, execution_price: float | None) -> None:
    assessment = assess_trade_in_window(
        _record(trade_intent="reduce_long", execution_price=execution_price, time_stop_days=1),
        _position_window(_execution_bars([(100.0, 101.0, 99.0, 100.0)] * 5), horizon=horizon),
    )

    assert assessment is not None
    assert assessment.status is AssessmentStatus.NOT_FILLED
    assert assessment.strategy_return is None
    assert assessment.residual_exit_reason is None
    assert assessment.residual_exit_date is None
    assert assessment.residual_exit_price is None
    assert any("not simulated" in item for item in assessment.limitations)


@pytest.mark.parametrize(
    ("high", "low", "reason", "price"),
    [(110.0, 99.0, "target", 110.0), (101.0, 90.0, "stop_loss", 90.0), (110.0, 90.0, "intraday_order_unknown", None)],
)
def test_residual_price_exit_precedes_time_stop(high: float, low: float, reason: str, price: float | None) -> None:
    assessment = assess_trade_in_window(
        _record(trade_intent="reduce_long", execution_price=100.0, target_price=110.0, stop_loss=90.0, time_stop_days=1),
        _position_window(_execution_bars([(100.0, high, low, 100.0)] * 5), horizon=5),
    )

    assert assessment is not None
    assert assessment.residual_exit_reason == reason
    assert assessment.residual_exit_date == "2026-01-15"
    assert assessment.residual_exit_price == price
    assert assessment.strategy_return == 0.0
    assert assessment.status is AssessmentStatus.INCONCLUSIVE


@pytest.mark.parametrize("position_advice", [None, "none"])
def test_reduce_long_without_time_stop_does_not_invent_residual_event(position_advice: str | None) -> None:
    assessment = assess_trade_in_window(
        _record(trade_intent="reduce_long", execution_price=100.0, position_advice=position_advice),
        _position_window(_constant_atr_bars(100.0), horizon=5),
    )

    assert assessment is not None
    assert assessment.residual_exit_reason is None
    assert assessment.residual_exit_price is None
    assert assessment.limitations


def test_no_remaining_position_does_not_simulate_a_residual_time_stop() -> None:
    assessment = assess_trade(
        _record(trade_intent="reduce_long", execution_price=100.0, position_advice="none", time_stop_days=1),
        _constant_atr_bars(100.0),
        horizon_days=1,
    )

    assert assessment is not None
    assert assessment.residual_exit_reason is None
    assert any("position_advice=none" in item for item in assessment.limitations)


@pytest.mark.parametrize(
    ("horizon_close", "expected_status"),
    [(110.0, AssessmentStatus.CORRECT), (90.0, AssessmentStatus.INCORRECT)],
)
def test_cover_short_measures_avoided_loss_or_opportunity_cost(
    horizon_close: float,
    expected_status: AssessmentStatus,
) -> None:
    assessment = assess_trade(
        _record(
            direction="bearish",
            trade_intent="cover_short",
            execution_price=100.0,
            execution_price_low=99.0,
            execution_price_high=101.0,
        ),
        _execution_bars([(100.0, 101.0, 99.0, horizon_close)]),
        horizon_days=1,
    )

    assert assessment is not None
    assert assessment.filled is True
    assert assessment.fill_price == 100.0
    assert assessment.exit_reason == "execution"
    assert assessment.strategy_return == pytest.approx((horizon_close - 100.0) / 100.0)
    assert assessment.status is expected_status


@pytest.mark.parametrize("intent", [None, "buy", "unknown"])
def test_missing_or_unsupported_intent_is_rejected(intent):
    with pytest.raises(ValueError, match="explicit supported trade intent"):
        assess_trade(_record(trade_intent=intent), _constant_atr_bars(103.0), horizon_days=1)


def test_hold_is_direction_only_and_does_not_fake_zero_return() -> None:
    assessment = assess_trade(
        _record(trade_intent="hold", position_advice="none"),
        _constant_atr_bars(103.0),
        horizon_days=1,
    )

    assert assessment is not None
    assert assessment.status is AssessmentStatus.CORRECT
    assert assessment.filled is False
    assert assessment.strategy_return is None
    assert "hold" in " ".join(assessment.limitations).lower()


def test_target_touched_possibly_before_fill_has_no_definite_return():
    plan = _record(trade_intent="open_long", execution_price=100, target_price=105, stop_loss=90)
    outcome = assess_trade(plan, _execution_bars([(108, 109, 99, 101)]), horizon_days=1)
    assert outcome.filled
    assert outcome.exit_reason == "intraday_order_unknown"
    assert outcome.strategy_return is None
