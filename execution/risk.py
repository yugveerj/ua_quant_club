"""Pre-trade validation helpers and portfolio-level risk management.

These checks are intentionally lightweight so they work in both `dry_run` and
paper/live modes without requiring live quote data.
"""

from __future__ import annotations

import re
from typing import Any, Optional

import pandas as pd

from execution.orders import Order, OrderSide
from logging_.trade_logger import TradeLogger
from utils.config import CONFIG


class PreTradeCheckError(ValueError):
    """Raised when an order fails pre-trade validation."""


_PAIR_ID_RE = re.compile(r"pair_id=([^|]+)")
_POSITION_RE = re.compile(r"position=(-?\d+)")
_BETA_RE = re.compile(r"beta=(-?\d+(?:\.\d+)?)")


def _extract_pair_id(notes: str) -> Optional[str]:
    if not notes:
        return None
    m = _PAIR_ID_RE.search(notes)
    return m.group(1).strip() if m else None


def _extract_position(notes: str) -> Optional[int]:
    if not notes:
        return None
    m = _POSITION_RE.search(notes)
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def _extract_beta(notes: str) -> Optional[float]:
    if not notes:
        return None
    m = _BETA_RE.search(notes)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def _extract_leg_label(notes: str) -> Optional[str]:
    """Return `leg1` / `leg2` if present in notes."""
    if not notes:
        return None
    if "leg1 " in notes or notes.startswith("leg1"):
        return "leg1"
    if "leg2 " in notes or notes.startswith("leg2"):
        return "leg2"
    return None


def run_pretrade_checks(order: Order, trade_logger: TradeLogger) -> None:
    """Run lightweight validations and duplicate suppression.

    The duplicate-suppression guard is only applied for `leg1` orders because
    entries for a single pair are submitted as two separate orders (leg1/leg2).
    """
    risk_cfg = CONFIG.get("risk", {}) if isinstance(CONFIG, dict) else {}
    max_shares_per_leg = float(risk_cfg.get("max_shares_per_leg", 1_000_000.0))
    notional_per_trade = float(
        CONFIG.get("backtest", {}).get("notional_per_trade", 10_000.0)
    )
    max_notional_factor = float(risk_cfg.get("max_notional_factor", 1.25))

    if order.quantity is None or float(order.quantity) <= 0:
        raise PreTradeCheckError(f"Order quantity must be > 0, got {order.quantity!r}")

    if float(order.quantity) > max_shares_per_leg:
        raise PreTradeCheckError(
            f"Order quantity {order.quantity!r} exceeds max_shares_per_leg={max_shares_per_leg}"
        )

    # Notional consistency: only possible if we have a limit price to estimate.
    if order.limit_price is not None:
        implied_leg_notional = float(order.quantity) * float(order.limit_price)

        leg_label = _extract_leg_label(order.notes)
        beta = _extract_beta(order.notes)
        if leg_label == "leg1":
            expected_notional = notional_per_trade
        elif leg_label == "leg2" and beta is not None:
            expected_notional = notional_per_trade * abs(beta)
        else:
            expected_notional = notional_per_trade

        if expected_notional > 0 and implied_leg_notional > expected_notional * max_notional_factor:
            raise PreTradeCheckError(
                f"Implied notional {implied_leg_notional:.2f} exceeds "
                f"expected {expected_notional:.2f} (factor {max_notional_factor})."
            )

    # Duplicate suppression: only for the leg1 order.
    leg_label = _extract_leg_label(order.notes)
    if leg_label != "leg1":
        return

    pair_id = _extract_pair_id(order.notes)
    position = _extract_position(order.notes)
    if not pair_id or position not in (1, -1):
        return

    expected_leg1_side = OrderSide.BUY if position == 1 else OrderSide.SHORT

    existing = trade_logger.get_trades(strategy_tag=order.strategy_tag)
    if existing is None or existing.empty:
        return

    # `notes` contains `pair_id=...` and also an `order_id=<uuid>|...` prefix.
    mask = (
        (existing["status"] == "FILLED")
        & (existing["side"] == expected_leg1_side.value)
        & existing["notes"].astype(str).str.contains(f"pair_id={pair_id}")
    )
    if bool(mask.any()):
        raise PreTradeCheckError(
            f"Duplicate pair entry blocked: pair_id={pair_id!r} already has a filled leg1."
        )


class PortfolioRiskManager:
    """Portfolio-level risk controls for pairs trading backtests.

    Enforces:
    - Maximum number of concurrent open positions
    - Maximum drawdown threshold (halt trading)
    - Maximum sector concentration (positions per sector)
    - Daily loss limit
    """

    def __init__(
        self,
        max_concurrent_positions: int = 5,
        max_drawdown_pct: float = 0.15,
        max_sector_positions: int = 2,
        daily_loss_limit: float = 500.0,
        total_capital: float = 100_000.0,
    ) -> None:
        self.max_concurrent_positions = max_concurrent_positions
        self.max_drawdown_pct = max_drawdown_pct
        self.max_sector_positions = max_sector_positions
        self.daily_loss_limit = daily_loss_limit
        self.total_capital = total_capital

        self._open_positions: dict[str, dict[str, Any]] = {}
        self._peak_equity = total_capital
        self._current_equity = total_capital
        self._daily_pnl = 0.0
        self._current_date: Optional[pd.Timestamp] = None
        self._halted = False
        self._halt_reason = ""

    @property
    def is_halted(self) -> bool:
        return self._halted

    @property
    def halt_reason(self) -> str:
        return self._halt_reason

    @property
    def current_drawdown_pct(self) -> float:
        if self._peak_equity <= 0:
            return 0.0
        return (self._peak_equity - self._current_equity) / self._peak_equity

    @property
    def n_open(self) -> int:
        return len(self._open_positions)

    def _check_date_rollover(self, date: pd.Timestamp) -> None:
        if self._current_date is None or date != self._current_date:
            self._daily_pnl = 0.0
            self._current_date = date

    def can_open(self, pair: str, sector: str, date: pd.Timestamp) -> tuple[bool, str]:
        """Check if a new position is allowed under risk limits."""
        self._check_date_rollover(date)

        if self._halted:
            return False, f"Trading halted: {self._halt_reason}"

        if len(self._open_positions) >= self.max_concurrent_positions:
            return False, f"Max concurrent positions ({self.max_concurrent_positions}) reached"

        sector_count = sum(
            1 for p in self._open_positions.values() if p["sector"] == sector
        )
        if sector_count >= self.max_sector_positions:
            return False, f"Max sector positions ({self.max_sector_positions}) in {sector}"

        if pair in self._open_positions:
            return False, f"Pair {pair} already open"

        return True, ""

    def open_position(
        self, pair: str, sector: str, date: pd.Timestamp, notional: float
    ) -> None:
        self._open_positions[pair] = {
            "sector": sector,
            "date": date,
            "notional": notional,
        }

    def close_position(self, pair: str, pnl: float, date: pd.Timestamp) -> None:
        self._check_date_rollover(date)
        self._open_positions.pop(pair, None)
        self._current_equity += pnl
        self._daily_pnl += pnl

        if self._current_equity > self._peak_equity:
            self._peak_equity = self._current_equity

        if self.current_drawdown_pct >= self.max_drawdown_pct:
            self._halted = True
            self._halt_reason = (
                f"Max drawdown {self.max_drawdown_pct:.1%} breached "
                f"(current: {self.current_drawdown_pct:.1%})"
            )

        if self._daily_pnl <= -self.daily_loss_limit:
            self._halted = True
            self._halt_reason = (
                f"Daily loss limit ${self.daily_loss_limit:.0f} breached "
                f"(today: ${self._daily_pnl:.0f})"
            )

    def summary(self) -> dict[str, Any]:
        return {
            "current_equity": round(self._current_equity, 2),
            "peak_equity": round(self._peak_equity, 2),
            "current_drawdown_pct": round(self.current_drawdown_pct, 4),
            "open_positions": self.n_open,
            "halted": self._halted,
            "halt_reason": self._halt_reason,
        }

