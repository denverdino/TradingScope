"""Decision-stage comparisons and daily price evidence in both report formats."""

import pytest

from tests.support.evaluation import EVALUATED_AT, completed_run, flat_future, market_bars
from tradingscope.agents.evaluation.evaluator import build_evaluation_record
from tradingscope.agents.evaluation.models import EvaluationRecord
from tradingscope.agents.evaluation.report import record_headline, render_records_html


def _order(intent, low, high, price, *, target=None, stop=None):
    return {
        "trade_intent": intent,
        "position_advice": "light",
        "time_stop_days": 3,
        "price_plan": {"execution_price_low": low, "execution_price_high": high, "execution_price": price, "target_price": target, "stop_loss": stop},
    }


def _evaluate(bar, trader, portfolio, *, previous_close=100, direction="bullish", stages=None):
    run = completed_run(
        direction=direction, action="sell" if direction == "bearish" else "buy", trader_updates=trader, portfolio_updates=portfolio, stages=stages
    )
    return build_evaluation_record(run, market_bars([bar], close=previous_close), "XLK", market_bars(flat_future([100])), [], 1, evaluated_at=EVALUATED_AT)


def _reports(record):
    return record_headline(record), render_records_html([record])


@pytest.mark.parametrize(
    ("bar", "previous_close", "trader_range", "pm_range", "expected_gaps"),
    [
        ((256.705, 261.18, 255.6306, 258.74), 254.12, (250, 251.5), (250, 251.5), ("日低高于上沿 4.13",)),
        ((366, 369.69, 362.80, 365.37), 353.34, (347, 350.50), (347, 349), ("日低高于上沿 12.30", "日低高于上沿 13.80")),
        ((245, 248, 243, 247), 250, (250, 252), (251, 253), ("日高低于下沿 2.00", "日高低于下沿 3.00")),
    ],
    ids=["amzn", "tsm", "below-both-orders"],
)
def test_unfilled_orders_compare_each_original_range_with_the_target_session(bar, previous_close, trader_range, pm_range, expected_gaps):
    record = _evaluate(bar, _order("open_long", *trader_range, trader_range[0]), _order("open_long", *pm_range, pm_range[0]), previous_close=previous_close)
    assert (record.market.session_high, record.market.session_low) == (bar[1], bar[2])
    for report in _reports(record):
        for low, high in (trader_range, pm_range):
            assert f"{low:.2f}–{high:.2f}" in report
        assert f"{bar[2]:.2f}–{bar[1]:.2f}" in report
        assert "开多未成交" in report
        for gap in expected_gaps:
            assert gap in report


def test_short_fill_at_daily_high_reports_price_evidence_and_intraday_limit():
    plan = _order("open_short", 493, 498, 496, target=487.5, stop=501.5)
    record = _evaluate((494.62, 495.87, 485.79, 487.20), plan, plan, previous_close=492.85, direction="bearish")
    for report in _reports(record):
        for detail in ("493.00–498.00", "日线触及", "开空模拟成交价 495.87", "止盈", "+1.69%", "触发时点和分批成交价未经验证"):
            assert detail in report


def test_comparison_keeps_each_trade_result_and_limits_research_to_direction():
    trader = _order("open_long", 100, 103, 101, target=110, stop=97)
    portfolio = {
        "trade_intent": "hold",
        "position_advice": "none",
        "decision": {"direction": "bullish", "action": "hold", "confidence": 0.52, "summary": "观望", "reasoning": ["风险"]},
    }
    record = _evaluate((98, 100, 94, 95), trader, portfolio)
    assert record.stage("trader").trade.filled  # The session high equals the lower end of the order.
    for report in _reports(record):
        for detail in ("研究经理", "看多 → 看多 → 看多", "开多 → 持有", "开多模拟成交价 100", "空仓观望", "日线触及"):
            assert detail in report


def test_direction_error_on_an_unfilled_short_keeps_strategy_return_unknown():
    plan = _order("open_short", 276.50, 277.50, 277, target=270, stop=280.6)
    record = _evaluate((278.52, 295.75, 278.40, 295.16), plan, plan, previous_close=274.96, direction="bearish")
    assert record.stage("portfolio_manager").trade.strategy_return is None
    for report in _reports(record):
        assert "标的+7.35%" in report.replace(" ", "")
        assert "错误" in report and "开空未成交" in report and "日低高于上沿 0.90" in report
        assert "持仓收益" not in report


def test_old_record_without_session_prices_or_other_stages_keeps_its_stored_result():
    plan = _order("open_long", None, None, 250)
    data = _evaluate((256, 261, 255, 259), plan, plan, stages=("portfolio_manager",)).model_dump(mode="json")
    data["market"].pop("session_high", None)
    data["market"].pop("session_low", None)
    record = EvaluationRecord.model_validate(data)
    for report in _reports(record):
        assert "开多未成交" in report and "250.00" in report
        assert "日低高于上沿" not in report and "日高低于下沿" not in report
