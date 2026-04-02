#!/usr/bin/env python3
"""Comprehensive pairs trading backtest with regime analysis, slippage, and portfolio risk.

Runs:
1. Full-sample cointegration scan (with Bonferroni correction)
2. Walk-forward backtest across multiple market regimes
3. Portfolio-level risk management
4. Performance metrics and regime comparison
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from alphas.pairs_trading.evaluation import count_pair_tests
from alphas.pairs_trading.strategy import (
    backtest_pair_rolling_beta,
    build_universe_for_scan,
    run_coint_scan,
)
from data.fetcher import fetch
from execution.risk import PortfolioRiskManager
from reports.metrics import (
    avg_hold_days,
    max_drawdown,
    performance_summary,
    profit_factor,
    sharpe_ratio,
    win_rate,
)
from utils.config import CONFIG

# ── Config ──────────────────────────────────────────────────────────────
bt_cfg = CONFIG["backtest"]
pt_cfg = CONFIG["pairs_trading"]
risk_cfg = CONFIG.get("portfolio_risk", {})
universe_raw = CONFIG["universe"]
universe = build_universe_for_scan(universe_raw)

REGIMES = {
    "Pre-COVID (2019)":          ("2019-01-01", "2019-12-31"),
    "COVID Crash (2020)":        ("2020-01-01", "2020-12-31"),
    "Recovery/Bull (2021)":      ("2021-01-01", "2021-12-31"),
    "Bear Market (2022)":        ("2022-01-01", "2022-12-31"),
    "Rally (2023)":              ("2023-01-01", "2023-12-31"),
    "OOS (2024)":                ("2024-01-01", "2024-12-31"),
}


def separator(title: str) -> None:
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def main() -> None:
    # ── 1. Fetch data ───────────────────────────────────────────────────
    separator("FETCHING DATA: 2019-01-01 to 2024-12-31")
    all_tickers = [t for sector in universe.values() for t in sector]
    prices = fetch(all_tickers, "2019-01-01", "2024-12-31")
    print(f"Loaded {len(prices)} trading days, {len(prices.columns)} tickers")
    print(f"Date range: {prices.index[0].date()} to {prices.index[-1].date()}")

    # ── 2. Cointegration scan (train period: 2019-2023) ─────────────────
    separator("COINTEGRATION SCAN (Bonferroni-corrected)")
    train_prices = prices.loc[:"2023-12-31"]
    n_tests = count_pair_tests(universe, train_prices)
    use_bonf = bool(pt_cfg.get("use_bonferroni", False))

    print(f"Bonferroni correction: {'ON' if use_bonf else 'OFF'}")
    print(f"Number of pair tests: {n_tests}")
    if use_bonf:
        effective_alpha = float(pt_cfg["coint_p_threshold"]) / n_tests
        print(f"Effective alpha: {pt_cfg['coint_p_threshold']} / {n_tests} = {effective_alpha:.6f}")
    else:
        effective_alpha = float(pt_cfg["coint_p_threshold"])
        print(f"Alpha threshold: {effective_alpha}")

    scan = run_coint_scan(
        train_prices,
        universe,
        float(pt_cfg["coint_p_threshold"]),
        n_total_tests=n_tests if use_bonf else None,
        max_half_life_days=float(pt_cfg["max_half_life_days"]) if pt_cfg.get("max_half_life_days") else None,
    )

    total_pairs = len(scan)
    coint_pairs = scan[scan["cointegrated"]]
    n_coint = len(coint_pairs)

    print(f"\nTotal pairs tested: {total_pairs}")
    print(f"Cointegrated pairs: {n_coint}")

    if n_coint == 0:
        # Fall back to no Bonferroni if too strict
        print("\n⚠ Bonferroni is too strict — no pairs survive. Re-running without it for comparison...")
        scan_no_bonf = run_coint_scan(
            train_prices,
            universe,
            float(pt_cfg["coint_p_threshold"]),
            n_total_tests=None,
            max_half_life_days=float(pt_cfg["max_half_life_days"]) if pt_cfg.get("max_half_life_days") else None,
        )
        coint_no_bonf = scan_no_bonf[scan_no_bonf["cointegrated"]]
        print(f"Without Bonferroni: {len(coint_no_bonf)} pairs survive")
        print("\nUsing non-Bonferroni pairs for backtest (but flagging this as a concern):")
        coint_pairs = coint_no_bonf
        n_coint = len(coint_pairs)

    if n_coint == 0:
        print("No cointegrated pairs found even without Bonferroni. Exiting.")
        return

    print(f"\n{'Pair':<20} {'Sector':<12} {'Coint p':<10} {'ADF p':<10} {'Beta':<8} {'Half-life':<10}")
    print("-" * 70)
    for _, row in coint_pairs.iterrows():
        hl = f"{row['half_life_days']:.1f}d" if not np.isnan(row["half_life_days"]) else "N/A"
        print(f"{row['ticker1']+'/'+row['ticker2']:<20} {row['sector']:<12} {row['coint_p']:<10.4f} {row['adf_p']:<10.4f} {row['beta']:<8.3f} {hl:<10}")

    # ── 3. Full-period backtest with portfolio risk ─────────────────────
    separator("FULL-PERIOD BACKTEST (2019-2024) WITH PORTFOLIO RISK")
    notional = float(bt_cfg["notional_per_trade"])
    tc = float(bt_cfg["transaction_cost"])
    slip = float(bt_cfg.get("slippage_bps", 0))
    print(f"Notional/trade: ${notional:,.0f}")
    print(f"Transaction cost: {tc*100:.2f}%")
    print(f"Slippage: {slip} bps")
    print(f"Max concurrent positions: {risk_cfg.get('max_concurrent_positions', 5)}")
    print(f"Max drawdown threshold: {risk_cfg.get('max_drawdown_pct', 0.15):.0%}")
    print(f"Max sector concentration: {risk_cfg.get('max_sector_positions', 2)}")

    risk_mgr = PortfolioRiskManager(
        max_concurrent_positions=int(risk_cfg.get("max_concurrent_positions", 5)),
        max_drawdown_pct=float(risk_cfg.get("max_drawdown_pct", 0.15)),
        max_sector_positions=int(risk_cfg.get("max_sector_positions", 2)),
        daily_loss_limit=float(risk_cfg.get("daily_loss_limit", 500)),
        total_capital=float(risk_cfg.get("total_capital", 100_000)),
    )

    # Also run WITHOUT risk management for comparison
    all_trades_raw: list[pd.DataFrame] = []

    all_trades: list[pd.DataFrame] = []
    all_equity: list[pd.DataFrame] = []
    pair_results: list[dict] = []
    blocked_entries = 0

    for _, row in coint_pairs.iterrows():
        t1, t2 = row["ticker1"], row["ticker2"]
        sector = row["sector"]
        pair_label = f"{t1}/{t2}"

        trades_df, equity_df = backtest_pair_rolling_beta(
            prices, t1, t2,
            beta_lookback=int(pt_cfg.get("beta_lookback", 252)),
            rebalance_every=int(pt_cfg.get("rebalance_every", 21)),
            zscore_window=int(pt_cfg["zscore_window"]),
            entry_z=float(pt_cfg["entry_z"]),
            exit_z=float(pt_cfg["exit_z"]),
            stop_z=float(pt_cfg["stop_z"]),
            notional=notional,
            transaction_cost=tc,
            entry_mode=str(pt_cfg.get("entry_mode", "cross")),
            slippage_bps=slip,
        )

        # Store raw (unfiltered) trades for comparison
        if len(trades_df) > 0:
            raw_copy = trades_df.copy()
            raw_copy["strategy_pair"] = pair_label
            all_trades_raw.append(raw_copy)

        # Apply portfolio risk filtering — process trades chronologically
        # We close positions before opening new ones on the same date
        if len(trades_df) > 0:
            kept_trades = []
            for _, trade in trades_df.iterrows():
                entry_date = pd.Timestamp(trade["entry_date"])
                exit_date = pd.Timestamp(trade["exit_date"])

                # Close previous position for this pair if it exists
                if pair_label in risk_mgr._open_positions:
                    # This shouldn't happen with the backtest engine (it's sequential)
                    # but handle it defensively
                    pass

                can, reason = risk_mgr.can_open(pair_label, sector, entry_date)
                if not can and risk_mgr.is_halted:
                    blocked_entries += 1
                    continue
                if not can:
                    blocked_entries += 1
                    continue

                risk_mgr.open_position(pair_label, sector, entry_date, notional)
                risk_mgr.close_position(pair_label, float(trade["net_pnl"]), exit_date)
                kept_trades.append(trade)

            if kept_trades:
                trades_df = pd.DataFrame(kept_trades)
            else:
                trades_df = pd.DataFrame()

        net_pnl = float(trades_df["net_pnl"].sum()) if len(trades_df) else 0.0
        n_trades = len(trades_df)

        pair_results.append({
            "pair": pair_label,
            "sector": sector,
            "n_trades": n_trades,
            "net_pnl": round(net_pnl, 2),
            "win_rate": round(win_rate(trades_df), 2) if n_trades else 0.0,
        })

        if len(trades_df):
            trades_df["strategy_pair"] = pair_label
            all_trades.append(trades_df)
        if len(equity_df):
            all_equity.append(equity_df.rename(columns={"equity": pair_label}))

    # ── Print per-pair results ──────────────────────────────────────────
    print(f"\nEntries blocked by risk manager: {blocked_entries}")
    print(f"\n{'Pair':<20} {'Sector':<12} {'Trades':<8} {'Net P&L':>10} {'Win Rate':>10}")
    print("-" * 60)
    for r in sorted(pair_results, key=lambda x: x["net_pnl"], reverse=True):
        print(f"{r['pair']:<20} {r['sector']:<12} {r['n_trades']:<8} ${r['net_pnl']:>9,.2f} {r['win_rate']:>9.0%}")

    # ── 3b. Raw (no risk filter) results ──────────────────────────────
    separator("RAW STRATEGY PERFORMANCE (no risk filters)")
    if all_trades_raw:
        raw_combined = pd.concat(all_trades_raw, ignore_index=True)
        raw_net = float(raw_combined["net_pnl"].sum())
        raw_gross = float(raw_combined["gross_pnl"].sum())
        raw_n = len(raw_combined)
        raw_wins = int((raw_combined["net_pnl"] > 0).sum())
        raw_stops = int(raw_combined["stop_hit"].sum()) if "stop_hit" in raw_combined.columns else 0
        print(f"Total trades:       {raw_n}")
        print(f"Winning trades:     {raw_wins} ({raw_wins/raw_n:.1%})")
        print(f"Stop-loss hits:     {raw_stops} ({raw_stops/raw_n:.1%})")
        print(f"Gross P&L:          ${raw_gross:>10,.2f}")
        print(f"Net P&L:            ${raw_net:>10,.2f}")
        print(f"Avg hold days:      {avg_hold_days(raw_combined):.1f}")
        print(f"Profit factor:      {profit_factor(raw_combined):.2f}")
        print(f"Win rate:           {win_rate(raw_combined):.1%}")

        # Regime breakdown on raw
        raw_combined["entry_date"] = pd.to_datetime(raw_combined["entry_date"])
        print(f"\n{'Regime':<25} {'Trades':>7} {'Net P&L':>12} {'Win Rate':>10}")
        print("-" * 55)
        for regime_name, (start, end) in REGIMES.items():
            mask = (raw_combined["entry_date"] >= start) & (raw_combined["entry_date"] <= end)
            rt = raw_combined[mask]
            n = len(rt)
            if n == 0:
                print(f"{regime_name:<25} {'--':>7} {'--':>12} {'--':>10}")
                continue
            net = float(rt["net_pnl"].sum())
            wr = float((rt["net_pnl"] > 0).sum()) / n
            print(f"{regime_name:<25} {n:>7} ${net:>11,.2f} {wr:>9.0%}")
    else:
        print("No raw trades.")

    # ── 4. Aggregate results ────────────────────────────────────────────
    separator("RISK-MANAGED PORTFOLIO RESULTS")
    if not all_trades:
        print("No trades executed. Strategy produced no signals.")
        return

    combined_trades = pd.concat(all_trades, ignore_index=True)
    total_net = float(combined_trades["net_pnl"].sum())
    total_gross = float(combined_trades["gross_pnl"].sum())
    total_tc = float(combined_trades["tc_cost"].sum())
    total_slip = float(combined_trades["slip_cost"].sum()) if "slip_cost" in combined_trades.columns else 0.0
    n_total = len(combined_trades)
    n_wins = int((combined_trades["net_pnl"] > 0).sum())
    n_stops = int(combined_trades["stop_hit"].sum()) if "stop_hit" in combined_trades.columns else 0

    print(f"Total trades:       {n_total}")
    print(f"Winning trades:     {n_wins} ({n_wins/n_total:.1%})")
    print(f"Stop-loss hits:     {n_stops} ({n_stops/n_total:.1%})")
    print(f"Gross P&L:          ${total_gross:>10,.2f}")
    print(f"Transaction costs:  ${total_tc:>10,.2f}")
    print(f"Slippage costs:     ${total_slip:>10,.2f}")
    print(f"Net P&L:            ${total_net:>10,.2f}")
    print(f"Avg hold days:      {avg_hold_days(combined_trades):.1f}")
    print(f"Profit factor:      {profit_factor(combined_trades):.2f}")

    # Build portfolio equity curve
    combined_equity = pd.concat(all_equity, axis=1).fillna(0).sum(axis=1)
    starting_cap = float(risk_cfg.get("total_capital", 100_000))
    portfolio_equity = starting_cap + combined_equity

    daily_returns = portfolio_equity.pct_change().dropna()
    perf = performance_summary(portfolio_equity, combined_trades, starting_capital=starting_cap)

    print(f"\nSharpe ratio:       {perf['sharpe_ratio']}")
    print(f"Sortino ratio:      {perf['sortino_ratio']}")
    print(f"Calmar ratio:       {perf['calmar_ratio']}")
    print(f"Max drawdown:       {perf['max_drawdown']:.2%}")

    # Portfolio risk manager final state
    risk_summary = risk_mgr.summary()
    print(f"\nFinal equity:       ${risk_summary['current_equity']:>10,.2f}")
    print(f"Peak equity:        ${risk_summary['peak_equity']:>10,.2f}")
    print(f"Max drawdown (RM):  {risk_summary['current_drawdown_pct']:.2%}")
    print(f"Trading halted:     {risk_summary['halted']}")
    if risk_summary["halted"]:
        print(f"Halt reason:        {risk_summary['halt_reason']}")

    # ── 5. Regime analysis ──────────────────────────────────────────────
    separator("REGIME ANALYSIS")
    print(f"\n{'Regime':<25} {'Trades':>7} {'Net P&L':>12} {'Win Rate':>10} {'Avg P&L/Trade':>14} {'Stops':>7}")
    print("-" * 80)

    combined_trades["entry_date"] = pd.to_datetime(combined_trades["entry_date"])

    for regime_name, (start, end) in REGIMES.items():
        mask = (combined_trades["entry_date"] >= start) & (combined_trades["entry_date"] <= end)
        regime_trades = combined_trades[mask]
        n = len(regime_trades)
        if n == 0:
            print(f"{regime_name:<25} {'--':>7} {'--':>12} {'--':>10} {'--':>14} {'--':>7}")
            continue
        net = float(regime_trades["net_pnl"].sum())
        wr = float((regime_trades["net_pnl"] > 0).sum()) / n
        avg_pnl = net / n
        stops = int(regime_trades["stop_hit"].sum()) if "stop_hit" in regime_trades.columns else 0
        print(f"{regime_name:<25} {n:>7} ${net:>11,.2f} {wr:>9.0%} ${avg_pnl:>13,.2f} {stops:>7}")

    # ── 6. Cost impact analysis (using raw trades) ─────────────────────
    separator("COST IMPACT ANALYSIS")
    if all_trades_raw:
        raw_all = pd.concat(all_trades_raw, ignore_index=True)
        r_gross = float(raw_all["gross_pnl"].sum())
        r_tc = float(raw_all["tc_cost"].sum())
        r_slip = float(raw_all["slip_cost"].sum()) if "slip_cost" in raw_all.columns else 0.0
        r_net = float(raw_all["net_pnl"].sum())
        print(f"Gross P&L (no costs):     ${r_gross:>10,.2f}")
        print(f"After transaction costs:  ${r_gross - r_tc:>10,.2f}  (TC drag: ${r_tc:>8,.2f})")
        print(f"After TC + slippage:      ${r_net:>10,.2f}  (slip drag: ${r_slip:>8,.2f})")
        print(f"Total cost drag:          ${r_tc + r_slip:>10,.2f}  ({(r_tc + r_slip) / max(abs(r_gross), 1) * 100:.1f}% of gross)")
        print(f"\nCosts turned a ${r_gross:,.2f} gross P&L into ${r_net:,.2f} net — ")
        if r_gross > 0 and r_net < 0:
            print(f"Transaction costs and slippage ERASED all profit and then some.")
        elif r_gross < 0:
            print(f"Strategy loses money even before costs.")
        else:
            print(f"Costs reduced profit by ${r_tc + r_slip:,.2f}.")

    # ── 7. Verdict ──────────────────────────────────────────────────────
    separator("FINAL VERDICT")
    issues = []
    positives = []

    # Use raw trade stats for verdict (more meaningful than risk-filtered 1 trade)
    if all_trades_raw:
        raw_all = pd.concat(all_trades_raw, ignore_index=True)
        raw_net = float(raw_all["net_pnl"].sum())
        raw_gross = float(raw_all["gross_pnl"].sum())
        raw_n = len(raw_all)
        raw_wins = int((raw_all["net_pnl"] > 0).sum())
        raw_wr = raw_wins / raw_n if raw_n else 0
        raw_pf = profit_factor(raw_all)
        raw_stops = int(raw_all["stop_hit"].sum()) if "stop_hit" in raw_all.columns else 0

        raw_all["entry_date"] = pd.to_datetime(raw_all["entry_date"])
        oos = raw_all[(raw_all["entry_date"] >= "2024-01-01")]
        oos_net = float(oos["net_pnl"].sum()) if len(oos) else 0

        if raw_wr > 0.50:
            positives.append(f"Good win rate ({raw_wr:.0%})")
        else:
            issues.append(f"Low win rate ({raw_wr:.0%})")

        if raw_pf > 1.0:
            positives.append(f"Profit factor above 1 ({raw_pf:.2f})")
        else:
            issues.append(f"Profit factor below 1 ({raw_pf:.2f}) — losers outweigh winners")

        if raw_net > 0:
            positives.append(f"Profitable net of all costs (+${raw_net:,.0f})")
        else:
            issues.append(f"Strategy loses ${abs(raw_net):,.0f} net of costs over full period")

        if raw_gross > 0 and raw_net <= 0:
            issues.append("Costs erode all gross profit — strategy is cost-sensitive")

        if oos_net < 0:
            issues.append(f"Out-of-sample (2024) loses ${abs(oos_net):,.0f} — poor generalization")
        elif oos_net > 0:
            positives.append(f"Out-of-sample (2024) is profitable (+${oos_net:,.0f})")

        if raw_stops / max(raw_n, 1) > 0.25:
            issues.append(f"High stop-loss rate ({raw_stops/raw_n:.0%}) — signals are noisy")

    if use_bonf and n_coint == 0:
        issues.append("No pairs survive Bonferroni correction — results use permissive pair selection")

    print("\nStrengths:")
    for p in positives:
        print(f"  + {p}")
    print("\nConcerns:")
    for i in issues:
        print(f"  - {i}")

    if len(issues) > len(positives):
        print("\nOverall: NOT recommended for live trading without significant improvements.")
    elif perf["sharpe_ratio"] > 1.0 and total_net > 0:
        print("\nOverall: Shows promise, but validate with more OOS data before trading real money.")
    else:
        print("\nOverall: Marginal — proceed with caution and small position sizes only.")


if __name__ == "__main__":
    main()
