"""Deterministic OHLC assessment for persisted trading decisions."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from io import StringIO
from typing import Sequence

import exchange_calendars

from tradingscope.agents.output import PositionSide, TradeIntent
from tradingscope.default_config import DEFAULT_CONFIG

from .models import AnalysisRecord

EVALUATION_CONFIG = DEFAULT_CONFIG["evaluation"]


@dataclass(frozen=True)
class MarketBar:
    """One daily OHLC snapshot, including a possible current-session bar."""

    session_date: date
    open: float
    high: float
    low: float
    close: float


class AssessmentStatus(StrEnum):
    """Deterministic outcome of a directional or executable assessment."""

    CORRECT = "correct"
    INCORRECT = "incorrect"
    INCONCLUSIVE = "inconclusive"
    ABSTAINED = "abstained"
    NOT_FILLED = "not_filled"


@dataclass(frozen=True)
class TradeAssessment:
    """Observed outcome over an evaluation-session horizon from the analysis date.

    For reduce_long, status and strategy_return describe only the sold portion's
    relative performance. Residual events carry no full-position return; a
    residual_exit_reason of horizon denotes valuation rather than execution.
    """

    horizon_days: int
    status: AssessmentStatus
    filled: bool
    fill_price: float | None
    exit_reason: str | None
    underlying_return: float
    strategy_return: float | None
    daily_atr_pct: float
    limitations: tuple[str, ...]
    strategy_return_basis: str | None = None
    residual_exit_reason: str | None = None
    residual_exit_date: str | None = None
    residual_exit_price: float | None = None
    position_side: PositionSide | None = None
    outcome_price: float | None = None


def parse_market_bars(csv_text: str) -> list[MarketBar]:
    """Parse vendor CSV into ascending, unique daily OHLC bars."""
    reader = csv.DictReader(StringIO(csv_text))
    if reader.fieldnames is None:
        raise ValueError("market CSV requires a header")

    fields = {name.strip().lower(): name for name in reader.fieldnames}
    date_field = next((fields[name] for name in ("timestamp", "date", "trade_date") if name in fields), None)
    required = {name: fields.get(name) for name in ("open", "high", "low", "close")}
    if date_field is None or any(field is None for field in required.values()):
        raise ValueError("market CSV requires a date and OHLC columns")

    bars: list[MarketBar] = []
    seen_dates: set[date] = set()
    for row in reader:
        try:
            session_date = date.fromisoformat(row[date_field].strip())
            raw_prices = {name: row[field] for name, field in required.items() if field is not None}
            if all(value is not None and not value.strip() for value in raw_prices.values()):
                continue
            prices = {name: float(value) for name, value in raw_prices.items()}
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid market bar") from exc
        if any(not math.isfinite(value) or value <= 0 for value in prices.values()):
            raise ValueError("market bar price must be finite and positive")
        if session_date in seen_dates:
            raise ValueError(f"duplicate market date: {session_date.isoformat()}")
        seen_dates.add(session_date)
        bars.append(MarketBar(session_date=session_date, **prices))

    return sorted(bars, key=lambda bar: bar.session_date)


def validate_horizon(horizon_days: object) -> int:
    """Reject horizons that are not configured for evaluation."""
    horizons = EVALUATION_CONFIG["horizons"]
    if type(horizon_days) is not int or horizon_days not in horizons:
        allowed = ", ".join(str(horizon) for horizon in horizons)
        raise ValueError(f"Invalid evaluation horizon {horizon_days}; allowed horizons are {allowed}.")
    return horizon_days


@dataclass(frozen=True)
class MarketWindow:
    """Reference close, normal daily range, and the sessions inside one horizon."""

    reference_bar: MarketBar
    daily_atr_pct: float
    horizon_bars: tuple[MarketBar, ...]

    @property
    def horizon_end(self) -> MarketBar:
        return self.horizon_bars[-1]


def market_window(bars: Sequence[MarketBar], analysis_date: date, horizon_days: int) -> MarketWindow | None:
    """Return the horizon window, or None until enough history and sessions exist."""
    validate_horizon(horizon_days)
    calendar = exchange_calendars.get_calendar("XNYS")
    target = calendar.date_to_session(analysis_date.isoformat(), direction="next")
    reference = calendar.previous_session(target).date()
    history_bars = EVALUATION_CONFIG["atr_history_bars"]
    ordered_bars = sorted(bars, key=lambda bar: bar.session_date)
    history = [bar for bar in ordered_bars if bar.session_date <= reference]
    target_bar = next((bar for bar in ordered_bars if bar.session_date == target.date()), None)
    if len(history) < history_bars or history[-1].session_date != reference or target_bar is None:
        return None
    reference_bar = history[-1]
    atr = _average_true_range(history[-history_bars:])
    return MarketWindow(reference_bar, atr / reference_bar.close, (target_bar,))


def assess_trade(
    record: AnalysisRecord,
    bars: Sequence[MarketBar],
    horizon_days: int,
) -> TradeAssessment | None:
    """Assess a record without network calls or inferred future prices."""
    if record.trade_intent not in {intent.value for intent in TradeIntent}:
        raise ValueError("evaluation requires an explicit supported trade intent")
    window = market_window(bars, date.fromisoformat(record.analysis_date), horizon_days)
    if window is None:
        return None
    return assess_trade_in_window(record, window)


def assess_trade_in_window(record: AnalysisRecord, window: MarketWindow) -> TradeAssessment:
    """Simulate a validated trade intent within an already prepared horizon."""
    horizon_days = len(window.horizon_bars)
    reference_bar = window.reference_bar
    daily_atr_pct = window.daily_atr_pct
    horizon_bar = window.horizon_end
    underlying_return = (horizon_bar.close - reference_bar.close) / reference_bar.close
    status = direction_status(record.direction, underlying_return)

    if record.trade_intent == "hold":
        if record.position_advice in {"light", "medium", "heavy"}:
            side = _held_side(record, reference_bar.close)
            if side is not None:
                _, price, reason = _simulate_position_exit(record, window.horizon_bars, 0, None, is_long=side == "long")
                value = _directional_return(side == "long", reference_bar.close, price) if price is not None else None
                notes = ("Existing position measured from the prior close, before costs.",)
                if record.position_side is None:
                    notes += ("Historical position side inferred from the stop and target bracketing the prior close.",)
                return TradeAssessment(
                    horizon_days=horizon_days,
                    status=_strategy_status(value),
                    filled=False,
                    fill_price=None,
                    exit_reason=reason,
                    underlying_return=underlying_return,
                    strategy_return=value,
                    daily_atr_pct=daily_atr_pct,
                    limitations=notes,
                    strategy_return_basis="prior_close_position_return",
                    position_side=side,
                    outcome_price=price,
                )
        return _direction_only_assessment(
            horizon_days,
            status,
            underlying_return,
            daily_atr_pct,
            "Positioned hold: the recorded side and protective levels do not identify an assessable plan."
            if record.position_advice in {"light", "medium", "heavy"}
            else "Flat hold: no position to simulate.",
        )

    future_window = list(window.horizon_bars)
    if record.trade_intent in {"open_long", "open_short"} and record.time_stop_days is not None:
        fill_window = future_window[: record.time_stop_days]
    else:
        fill_window = future_window
    limitations: tuple[str, ...] = ()
    return_basis = None
    if record.trade_intent == "reduce_long":
        return_basis = "exit_relative_performance"
        limitations = (
            "strategy_return measures only the reduced portion's avoided loss or opportunity cost, not full-position return. "
            "Full-position return is unavailable without position quantity, reduction size and cost basis.",
            "OHLC range touches and exits are simulations, not evidence of actual execution. "
            "Narrative conditions are not evaluated; time stops use trading sessions from the analysis date.",
        )
    fill = _first_fill(record, fill_window)
    if fill is None:
        if record.trade_intent == "reduce_long":
            limitations += ("Reduction was not filled; existing-position exits are not simulated.",)
        return TradeAssessment(
            horizon_days=horizon_days,
            status=AssessmentStatus.NOT_FILLED,
            filled=False,
            fill_price=None,
            exit_reason="not_filled",
            underlying_return=underlying_return,
            strategy_return=None,
            daily_atr_pct=daily_atr_pct,
            limitations=limitations,
            strategy_return_basis=return_basis,
        )

    fill_index, fill_price = fill
    residual_exit_reason = None
    residual_exit_date = None
    residual_exit_price = None
    if record.trade_intent in {"open_long", "open_short"}:
        strategy_return, exit_reason = _simulate_open_trade(
            record,
            future_window,
            fill_index,
            fill_price,
        )
        if exit_reason == "horizon":
            limitations += (
                "The session close values the still-open position; horizon is not an exit or forced liquidation. "
                "The holding deadline remains independent of the one-session forecast.",
            )
    elif record.trade_intent in {"reduce_long", "close_long"}:
        strategy_return = (fill_price - horizon_bar.close) / fill_price
        exit_reason = "execution"
        if record.trade_intent == "reduce_long":
            if record.position_advice == "none":
                limitations += ("position_advice=none specifies no residual position; residual exits are not simulated.",)
            elif record.time_stop_days is None:
                limitations += ("No residual time-stop deadline was specified; residual exits are not simulated.",)
            elif fill_index + 1 > record.time_stop_days:
                limitations += ("Reduction filled after the time-stop deadline; pre-reduction position exits are not simulated.",)
            else:
                residual_bar, residual_exit_price, residual_exit_reason = _simulate_position_exit(record, future_window, fill_index, fill_price, is_long=True)
                residual_exit_date = residual_bar.session_date.isoformat()
                limitations += (
                    "Residual exits assume the position remains after reduction. Daily OHLC cannot determine same-session event order; "
                    "unresolved event order is reported explicitly. A horizon result is a valuation, not an exit.",
                )
                if residual_exit_reason == "horizon":
                    limitations += ("Residual time-stop deadline is beyond the evaluation horizon; no time-stop exit is simulated yet.",)
    elif record.trade_intent == "cover_short":
        strategy_return = (horizon_bar.close - fill_price) / fill_price
        exit_reason = "execution"

    return TradeAssessment(
        horizon_days=horizon_days,
        status=_strategy_status(strategy_return),
        filled=True,
        fill_price=fill_price,
        exit_reason=exit_reason,
        underlying_return=underlying_return,
        strategy_return=strategy_return,
        daily_atr_pct=daily_atr_pct,
        limitations=limitations,
        strategy_return_basis=return_basis,
        residual_exit_reason=residual_exit_reason,
        residual_exit_date=residual_exit_date,
        residual_exit_price=residual_exit_price,
    )


def _held_side(record: AnalysisRecord, prior_close: float) -> PositionSide | None:
    target, stop = record.target_price, record.stop_loss
    if target is None or stop is None or target == stop:
        return None
    side = "long" if target > stop else "short"
    if record.position_side is not None:
        return side if side == record.position_side else None
    return side if min(stop, target) < prior_close < max(stop, target) else None


def _direction_only_assessment(
    horizon_days: int,
    status: AssessmentStatus,
    underlying_return: float,
    daily_atr_pct: float,
    limitation: str,
) -> TradeAssessment:
    return TradeAssessment(
        horizon_days=horizon_days,
        status=status,
        filled=False,
        fill_price=None,
        exit_reason=None,
        underlying_return=underlying_return,
        strategy_return=None,
        daily_atr_pct=daily_atr_pct,
        limitations=(limitation,),
    )


def _first_fill(
    record: AnalysisRecord,
    future_bars: Sequence[MarketBar],
) -> tuple[int, float] | None:
    if record.execution_price is None:
        return None
    range_low = record.execution_price_low if record.execution_price_low is not None else record.execution_price
    range_high = record.execution_price_high if record.execution_price_high is not None else record.execution_price
    for index, bar in enumerate(future_bars):
        intersection_low = max(range_low, bar.low)
        intersection_high = min(range_high, bar.high)
        if intersection_low <= intersection_high:
            fill_price = min(max(record.execution_price, intersection_low), intersection_high)
            return index, fill_price
    return None


def _simulate_open_trade(
    record: AnalysisRecord,
    future_bars: Sequence[MarketBar],
    fill_index: int,
    fill_price: float,
) -> tuple[float | None, str]:
    is_long = record.trade_intent == "open_long"
    _bar, exit_price, exit_reason = _simulate_position_exit(record, future_bars, fill_index, fill_price, is_long=is_long)
    if exit_price is None:
        return None, exit_reason
    return _directional_return(is_long, fill_price, exit_price), exit_reason


def _price_exit(record: AnalysisRecord, low: float, high: float, *, is_long: bool) -> tuple[float | None, str] | None:
    stopped = record.stop_loss is not None and (low <= record.stop_loss if is_long else high >= record.stop_loss)
    targeted = record.target_price is not None and (high >= record.target_price if is_long else low <= record.target_price)
    if stopped and targeted:
        return None, "intraday_order_unknown"
    if stopped:
        return record.stop_loss, "stop_loss"
    if targeted:
        return record.target_price, "target"
    return None


def _simulate_position_exit(
    record: AnalysisRecord,
    future_bars: Sequence[MarketBar],
    fill_index: int,
    fill_price: float | None,
    *,
    is_long: bool,
) -> tuple[MarketBar, float | None, str]:
    """Simulate price exits before the analysis-relative time stop, or value at horizon.

    An existing position (no new fill) has active protection from the first open.
    """
    for index in range(fill_index, len(future_bars)):
        bar = future_bars[index]
        if fill_price is None or index > fill_index:
            gap_exit = _price_exit(record, bar.open, bar.open, is_long=is_long)
            if gap_exit is not None:
                return bar, bar.open, gap_exit[1]
        price_exit = _price_exit(record, bar.low, bar.high, is_long=is_long)
        if price_exit is not None:
            level, reason = price_exit
            if fill_price is not None and index == fill_index and level is not None:
                # A level on the open side of the fill could have been touched before entry.
                # A close at or beyond it proves a subsequent crossing.
                if (level > fill_price and bar.open > fill_price and bar.close < level) or (level < fill_price and bar.open < fill_price and bar.close > level):
                    return bar, None, "intraday_order_unknown"
            return bar, *price_exit
        if record.time_stop_days is not None and index + 1 >= record.time_stop_days:
            return bar, bar.close, "time_stop"

    return future_bars[-1], future_bars[-1].close, "horizon"


def _directional_return(is_long: bool, fill_price: float, exit_price: float) -> float:
    if is_long:
        return (exit_price - fill_price) / fill_price
    return (fill_price - exit_price) / fill_price


def _strategy_status(strategy_return: float | None) -> AssessmentStatus:
    if strategy_return is None:
        return AssessmentStatus.INCONCLUSIVE
    if strategy_return > 0:
        return AssessmentStatus.CORRECT
    if strategy_return < 0:
        return AssessmentStatus.INCORRECT
    return AssessmentStatus.INCONCLUSIVE


def _average_true_range(history: Sequence[MarketBar]) -> float:
    true_ranges: list[float] = []
    previous_close = history[0].close
    for bar in history[1:]:
        candidates = [
            bar.high - bar.low,
            abs(bar.high - previous_close),
            abs(bar.low - previous_close),
        ]
        true_ranges.append(max(candidates))
        previous_close = bar.close
    return sum(true_ranges) / len(true_ranges)


def direction_status(direction: str, observed_return: float) -> AssessmentStatus:
    """Score a signed close-to-close call; neutral explicitly abstains."""
    if direction == "neutral":
        return AssessmentStatus.ABSTAINED
    if direction not in {"bullish", "bearish"}:
        raise ValueError(f"Unsupported direction: {direction}")
    return _strategy_status(observed_return if direction == "bullish" else -observed_return)
