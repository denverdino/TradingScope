"""Plain-text and HTML rendering of evaluation records and the track record."""

from __future__ import annotations

from collections import defaultdict
from html import escape
from typing import Sequence

from .models import EvaluationRecord, MarketOutcome, StageEvaluation, effective_return_basis
from .track_record import DirectionSkill, TrackRecord

STAGE_LABELS = {
    "market_analyst": "市场分析师",
    "fundamentals_analyst": "基本面分析师",
    "news_analyst": "新闻分析师",
    "social_media_analyst": "社交媒体分析师",
    "research_manager": "研究经理",
    "trader": "交易员",
    "portfolio_manager": "投资组合经理",
}

DIRECTIONS = {"bullish": "看多", "bearish": "看空", "neutral": "中性"}
DIRECTION_RESULTS = {"correct": "正确", "incorrect": "错误", "abstained": "未给出涨跌方向", "inconclusive": "收平"}
TRADE_INTENTS = {"open_long": "开多", "open_short": "开空", "reduce_long": "减多", "close_long": "平多", "cover_short": "平空"}
EXIT_REASONS = {
    "horizon": "收盘估值（未退出）",
    "target": "止盈",
    "stop_loss": "止损",
    "time_stop": "到期退出",
    "execution": "成交",
    "intraday_order_unknown": "日内顺序不明",
}


def _percent(value: float | None) -> str:
    return f"{value:+.2%}" if value is not None else "-"


def _rate(value: float | None) -> str:
    return f"{value:.0%}" if value is not None else "-"


def _trade_summary(stage: StageEvaluation) -> str:
    trade = stage.trade
    if trade is None:
        return "-"
    if trade.trade_intent == "hold":
        if trade.status == "no_position":
            return "空仓观望"
        if not trade.simulated:
            return "持有原仓位（方向或保护价位信息不足）"
        side = "既有多头" if trade.position_side == "long" else "既有空头"
        if trade.exit_reason == "intraday_order_unknown":
            return f"{side}，止盈止损均触及，日内顺序不明"
        return f"{side}，{EXIT_REASONS[trade.exit_reason]} {trade.outcome_price:.2f}，相对前收 {_percent(trade.strategy_return)}"
    if not trade.filled:
        return f"{TRADE_INTENTS[trade.trade_intent]}未成交"
    fill = f"{TRADE_INTENTS[trade.trade_intent]}模拟成交价 {trade.fill_price:g}"
    if trade.exit_reason == "intraday_order_unknown":
        return f"{fill}，日线无法确定退出顺序，收益未知"
    basis = "持仓收益" if effective_return_basis(trade) == "position_return" else "已执行部分相对继续持有"
    summary = f"{fill}，{EXIT_REASONS.get(trade.exit_reason, '-')}，{basis} {_percent(trade.strategy_return)}"
    if trade.residual_exit_reason is not None:
        summary += f"，剩余仓位{EXIT_REASONS[trade.residual_exit_reason]}"
        if trade.residual_exit_price is not None:
            summary += f" {trade.residual_exit_price:g}"
    return summary


def _session_range(market: MarketOutcome) -> str:
    if market.session_low is None or market.session_high is None:
        return ""
    return f" 日内区间 {market.session_low:.2f}–{market.session_high:.2f}"


def _execution_cells(record: EvaluationRecord, stage: StageEvaluation | None) -> tuple[str, str, str]:
    """Read the original order and explain its stored simulation without rescoring it."""
    if stage is None or stage.trade is None:
        return "—", "—", "—"
    trade = stage.trade
    summary = _trade_summary(stage)
    if trade.trade_intent == "hold":
        return "持有", "—", summary

    intent = TRADE_INTENTS[trade.trade_intent]
    if trade.filled:
        summary += "，日线触及。盘中信号（如滞涨、放量）的触发时点和分批成交价未经验证"
    plan = record.source_outputs[stage.stage].get("price_plan")
    if not isinstance(plan, dict):
        return intent, "—", summary
    low = plan.get("execution_price_low") or plan.get("execution_price")
    high = plan.get("execution_price_high") or plan.get("execution_price")
    if not isinstance(low, (int, float)) or not isinstance(high, (int, float)):
        return intent, "—", summary
    prices = f"{low:.2f}–{high:.2f}" if low != high else f"{low:.2f}"
    prices = f"{plan.get('currency') or ''} {prices}".strip()

    if trade.status == "not_filled" and record.horizon == 1:
        market = record.market
        if market.session_low is not None and market.session_low > high:
            summary += f"，日低高于上沿 {market.session_low - high:.2f}"
        elif market.session_high is not None and market.session_high < low:
            summary += f"，日高低于下沿 {low - market.session_high:.2f}"
    return intent, prices, summary


def _plan_comparison(record: EvaluationRecord) -> dict[str, str]:
    research = record.stage("research_manager")
    trader = record.stage("trader")
    portfolio = record.stage("portfolio_manager")
    directions = " → ".join(DIRECTIONS[stage.direction] if stage else "—" for stage in (research, trader, portfolio))
    trader_intent, trader_prices, trader_result = _execution_cells(record, trader)
    pm_intent, pm_prices, pm_result = _execution_cells(record, portfolio)
    return {
        "股票": record.ticker,
        "方向（研究经理 → 交易员 → 组合经理）": directions,
        "交易意图": f"{trader_intent} → {pm_intent}",
        "执行区间": f"{trader_prices} → {pm_prices}",
        "模拟结果": f"交易员：{trader_result}。组合经理：{pm_result}",
    }


def _shock_summary(record: EvaluationRecord) -> str:
    if not record.market.shock_sessions:
        return "无"
    return "；".join(
        f"{shock.session_date.isoformat()} {shock.classification.value} 超额{_percent(shock.excess_return)}" for shock in record.market.shock_sessions
    )


def record_headline(record: EvaluationRecord) -> str:
    portfolio = record.stage("portfolio_manager")
    market = record.market
    comparison = " | ".join(f"{label}={value}" for label, value in _plan_comparison(record).items())
    return (
        f"[{record.ticker}|{record.analysis_date.isoformat()}|{record.horizon}交易日|{market.sample_class.value}] "
        f"评估交易日：{record.horizon_end_session.isoformat()} 标的{_percent(market.underlying_return)} 基准{market.benchmark_symbol}{_percent(market.benchmark_return)} "
        f"超额{market.excess_return * 100:+.2f}个百分点 PM方向={DIRECTIONS[portfolio.direction] if portfolio else '-'}"
        f"/{DIRECTION_RESULTS[portfolio.direction_status] if portfolio else '-'} 交易={_trade_summary(portfolio) if portfolio else '-'} 冲击={_shock_summary(record)}"
        f"{_session_range(market)}\n交易员 → 组合经理 | {comparison}"
    )


def render_records_html(records: Sequence[EvaluationRecord]) -> str:
    grouped: dict[str, dict[str, list[EvaluationRecord]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        grouped[record.ticker][record.analysis_date.isoformat()].append(record)

    parts = []
    for ticker, by_date in grouped.items():
        parts.append(f"<h2>{escape(ticker)}</h2>")
        for analysis_date, items in sorted(by_date.items()):
            parts.append(f"<h3>分析日期：{analysis_date}</h3>")
            for record in sorted(items, key=lambda item: item.horizon):
                market = record.market
                parts.append(
                    f"<h4>[{record.horizon}交易日|{market.sample_class.value}] 评估交易日：{record.horizon_end_session.isoformat()}，"
                    f"标的 {_percent(market.underlying_return)}，"
                    f"基准 {escape(market.benchmark_symbol)} {_percent(market.benchmark_return)}，超额 {market.excess_return * 100:+.2f} 个百分点，"
                    f"冲击：{escape(_shock_summary(record))}{_session_range(market)}</h4>"
                )
                comparison = _plan_comparison(record)
                headers = "".join(f"<th>{escape(label)}</th>" for label in comparison)
                cells = "".join(f"<td>{escape(value)}</td>" for value in comparison.values())
                parts.append(f"<table><caption>交易员 → 组合经理</caption><tr>{headers}</tr><tr>{cells}</tr></table>")
                parts.append("<table><tr><th>角色</th><th>方向</th><th>方向置信度</th><th>个股方向判定</th><th>模拟假设</th></tr>")
                for stage in record.stages:
                    details = ""
                    if stage.trade and stage.trade.limitations:
                        details = "<details><summary>模拟假设</summary>" + escape(" ".join(stage.trade.limitations)) + "</details>"
                    parts.append(
                        f"<tr><td>{STAGE_LABELS.get(stage.stage, escape(stage.stage))}</td><td>{DIRECTIONS[stage.direction]}</td>"
                        f"<td>{stage.confidence:.0%}</td><td>{DIRECTION_RESULTS[stage.direction_status]}</td><td>{details}</td></tr>"
                    )
                parts.append("</table>")
    return "\n".join(parts)


def _return_summary(cell) -> str:
    if cell.risk is None:
        return "-"
    return (
        "；".join(f"{item.trade_intent}/{item.return_basis} n={item.n} 均值={_percent(item.mean_strategy_return)}" for item in cell.risk.return_performance)
        or "-"
    )


def _skill_summary(skill: DirectionSkill) -> str:
    return (
        f"样本={skill.n} 已评分={skill.decided}/{skill.n} 中性={skill.abstained} 收平未评分={skill.inconclusive} "
        f"命中={skill.correct}/{skill.decided}（{_rate(skill.hit_rate)}） 同样本始终看多={skill.always_bullish_correct}/{skill.decided} "
        f"始终看空={skill.always_bearish_correct}/{skill.decided}"
    )


def render_track_record_text(track_record: TrackRecord) -> str:
    lines = [f"Track Record（分母少于 {track_record.min_samples} 时仅列计数）"]
    for cell in track_record.cells:
        lines.append(f"{cell.scope}/{cell.stage}/h{cell.horizon} {_skill_summary(cell.direction)}")
        for bucket in cell.calibration:
            upper = f"{bucket.upper:.0%})" if bucket.upper is not None else "100%]"
            lines.append(f"置信度 [{bucket.lower:.0%}, {upper} {_skill_summary(bucket.skill)}")
        if cell.risk is not None:
            lines.append(
                f"模拟成交={cell.risk.filled}/{cell.risk.n} 退出顺序未知={cell.risk.ambiguous_exits} 剩余仓位顺序未知={cell.risk.ambiguous_residual_exits} "
                f"既有仓位已评估={cell.risk.positioned_holds_assessed} 既有仓位止损={cell.risk.held_stop_losses} 既有仓位信息不足={cell.risk.positioned_holds_unassessed} 剩余仓位止损率={_rate(cell.risk.residual_stop_rate)} {_return_summary(cell)}"
            )
    return "\n".join(lines)


def render_track_record_html(track_record: TrackRecord) -> str:
    parts = [
        f"<h2>Track Record（样本少于 {track_record.min_samples} 时只显示 n）</h2>",
        "<table><tr><th>范围</th><th>角色</th><th>周期</th><th>个股方向与基线（干净样本）</th><th>开仓/剩余仓位顺序未知数</th><th>既有仓位（已评估 / 止损 / 信息不足）</th>"
        "<th>交易 n</th><th>成交率</th><th>止损率</th><th>剩余仓位止损率</th><th>分口径收益（非完整持仓收益）</th></tr>",
    ]
    for cell in track_record.cells:
        risk = cell.risk
        parts.append(
            f"<tr><td>{escape(cell.scope)}</td><td>{STAGE_LABELS.get(cell.stage, escape(cell.stage))}</td><td>{cell.horizon}交易日</td><td>{_skill_summary(cell.direction)}</td>"
            f"<td>{f'{risk.ambiguous_exits} / {risk.ambiguous_residual_exits}' if risk else '-'}</td><td>{f'{risk.positioned_holds_assessed} / {risk.held_stop_losses} / {risk.positioned_holds_unassessed}' if risk else '-'}</td>"
            f"<td>{risk.n if risk else '-'}</td><td>{_rate(risk.fill_rate) if risk else '-'}</td>"
            f"<td>{_rate(risk.stop_rate) if risk else '-'}</td><td>{_rate(risk.residual_stop_rate) if risk else '-'}</td>"
            f"<td>{escape(_return_summary(cell))}</td></tr>"
        )
    parts.extend(["</table>", "<h3>置信度校准</h3><table><tr><th>范围/角色/周期</th><th>置信度区间</th><th>n</th><th>方向命中率</th></tr>"])
    for cell in track_record.cells:
        for bucket in cell.calibration:
            upper = f"{bucket.upper:.0%})" if bucket.upper is not None else "100%]"
            parts.append(
                f"<tr><td>{escape(cell.scope)}/{escape(cell.stage)}/{cell.horizon}交易日</td>"
                f"<td>[{bucket.lower:.0%}, {upper}</td><td>{bucket.skill.n}</td><td>{_skill_summary(bucket.skill)}</td></tr>"
            )
    parts.extend(
        ["</table>", "<h3>PM 与分析师方向一致性（非因果归因）</h3><table><tr><th>范围/周期/分析师</th><th>一致 n/命中率</th><th>不一致 n/命中率</th></tr>"]
    )
    for item in track_record.attribution:
        parts.append(
            f"<tr><td>{escape(item.scope)}/{item.horizon}交易日/{escape(item.analyst_stage)}</td>"
            f"<td>{_skill_summary(item.agreed)}</td><td>{_skill_summary(item.disagreed)}</td></tr>"
        )
    parts.append("</table>")
    return "\n".join(parts)
