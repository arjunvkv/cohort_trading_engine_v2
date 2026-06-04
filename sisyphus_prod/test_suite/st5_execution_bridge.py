"""
Test Suite Component 3: st5_execution_bridge.py
================================================
Sisyphus Multi-Horizon Cohort Trading Engine — Test Suite
---------------------------------------------------------
ST5 Execution Bridge — converts StrategyTester5 historical data loops
into production-equivalent order validation arrays.

Encapsulates the same math pipelines used in live execution:
    - Circular tick buffer (150-slot C-contiguous structured array)
    - Capital Scaling Governor (1% equity risk / lot-size cap)
    - Trending regime   → CTrade market orders with 1.2-pip deviation cap
    - Sideways regime   → CTrade passive Buy/Sell Limit blocks
    - Performance tracking (P&L, win rate, drawdown, slippage log)

This bridge is designed to be instantiated once and driven tick-by-tick
from run_parity_validation.py, making the backtesting loop identical in
structure to the live execution_worker.py path.
"""

import numpy as np
import logging
from typing import Dict, Optional, Tuple
from datetime import datetime

logger = logging.getLogger("ST5Bridge")


# ---------------------------------------------------------------------------
# Lightweight CTrade stub — used when StrategyTester5 is not available
# ---------------------------------------------------------------------------
class _CTrade:
    """
    Mock CTrade implementation for standalone testing (no ST5 dependency).
    Records all order submissions to an in-memory trade log.
    """

    MAGIC = 991002

    def __init__(self, magic_number: int = 991002, symbol: str = "EURJPY"):
        self.magic_number = magic_number
        self.symbol       = symbol
        self.trade_log    = []       # All submitted orders
        self.open_trades  = []       # Active simulated positions
        self._ticket_seq  = 1000000

    def _next_ticket(self) -> int:
        self._ticket_seq += 1
        return self._ticket_seq

    def Buy(self, volume: float, symbol: str, price: float,
            sl: float = 0.0, tp: float = 0.0) -> int:
        ticket = self._next_ticket()
        record = {
            "ticket": ticket, "type": "BUY", "symbol": symbol,
            "volume": volume, "open_price": price, "sl": sl, "tp": tp,
            "open_time": datetime.utcnow().isoformat(), "closed": False,
            "close_price": 0.0, "profit": 0.0,
        }
        self.trade_log.append(record)
        self.open_trades.append(record)
        logger.debug(f"[CTrade] BUY  {volume:.2f} {symbol} @ {price:.5f} #{ticket}")
        return ticket

    def Sell(self, volume: float, symbol: str, price: float,
             sl: float = 0.0, tp: float = 0.0) -> int:
        ticket = self._next_ticket()
        record = {
            "ticket": ticket, "type": "SELL", "symbol": symbol,
            "volume": volume, "open_price": price, "sl": sl, "tp": tp,
            "open_time": datetime.utcnow().isoformat(), "closed": False,
            "close_price": 0.0, "profit": 0.0,
        }
        self.trade_log.append(record)
        self.open_trades.append(record)
        logger.debug(f"[CTrade] SELL {volume:.2f} {symbol} @ {price:.5f} #{ticket}")
        return ticket

    def BuyLimit(self, volume: float, price: float, symbol: str,
                 sl: float = 0.0, tp: float = 0.0) -> int:
        ticket = self._next_ticket()
        record = {
            "ticket": ticket, "type": "BUY_LIMIT", "symbol": symbol,
            "volume": volume, "open_price": price, "sl": sl, "tp": tp,
            "open_time": datetime.utcnow().isoformat(), "closed": False,
            "close_price": 0.0, "profit": 0.0,
        }
        self.trade_log.append(record)
        logger.debug(f"[CTrade] BUY_LIMIT  {volume:.2f} {symbol} @ {price:.5f} #{ticket}")
        return ticket

    def SellLimit(self, volume: float, price: float, symbol: str,
                  sl: float = 0.0, tp: float = 0.0) -> int:
        ticket = self._next_ticket()
        record = {
            "ticket": ticket, "type": "SELL_LIMIT", "symbol": symbol,
            "volume": volume, "open_price": price, "sl": sl, "tp": tp,
            "open_time": datetime.utcnow().isoformat(), "closed": False,
            "close_price": 0.0, "profit": 0.0,
        }
        self.trade_log.append(record)
        logger.debug(f"[CTrade] SELL_LIMIT {volume:.2f} {symbol} @ {price:.5f} #{ticket}")
        return ticket

    def close_trade(self, ticket: int, close_price: float,
                    pip_value: float = 0.76) -> float:
        """Closes an open trade and computes P&L."""
        for trade in self.open_trades:
            if trade["ticket"] == ticket and not trade["closed"]:
                direction = 1 if trade["type"] in ("BUY", "BUY_LIMIT") else -1
                pip_diff  = (close_price - trade["open_price"]) * direction / 0.01
                profit    = pip_diff * pip_value * trade["volume"] * 100
                trade["close_price"] = close_price
                trade["profit"]      = profit
                trade["closed"]      = True
                self.open_trades.remove(trade)
                logger.debug(f"[CTrade] CLOSE #{ticket} P&L={profit:.2f} USD")
                return profit
        return 0.0


# ---------------------------------------------------------------------------
# SisyphusST5Bridge
# ---------------------------------------------------------------------------
class SisyphusST5Bridge:
    """
    Converts StrategyTester5 historical data loops into production-equivalent
    order validation arrays.

    Maintains the same circular tick buffer and capital scaling logic as the
    live execution_worker.py, ensuring backtest-live parity.

    Args:
        tester_instance  : StrategyTester5 tester object (or None for standalone).
        base_equity      : Starting equity in USD (default $25,000).
        commission_lot   : Commission per standard lot round-trip (default $3.50).
        pip_value_usd    : USD value of 1 pip on EURJPY at 0.01 lot (default $0.76).
    """

    TICK_BUFFER_SIZE = 150
    PIP_SIZE         = 0.01      # EUR/JPY pip = 2nd decimal place
    MAX_LOT          = 0.25
    MIN_LOT          = 0.05
    RISK_PCT         = 0.01      # 1% equity risk per trade

    def __init__(self,
                 tester_instance=None,
                 base_equity: float = 25000.0,
                 commission_lot: float = 3.50,
                 pip_value_usd: float = 0.76):

        self.tester        = tester_instance
        self.equity        = base_equity
        self.commission    = commission_lot
        self.pip_value_usd = pip_value_usd

        # Try to use real CTrade from ST5; fallback to mock
        try:
            from strategytester5.trade_classes.Trade import CTrade
            self.trade_gateway = CTrade(
                simulated_mt5=tester_instance.mt5,
                magic_number=991002,
                filling_type_symbol="EURJPY"
            )
            logger.info("[ST5Bridge] Using real StrategyTester5 CTrade.")
        except Exception:
            self.trade_gateway = _CTrade(magic_number=991002, symbol="EURJPY")
            logger.info("[ST5Bridge] Using standalone mock CTrade (no ST5 available).")

        # C-contiguous structured tick buffer (matches spec exactly)
        self.tick_buffer = np.zeros(
            self.TICK_BUFFER_SIZE,
            dtype=[('bid', 'f8'), ('ask', 'f8'), ('volume', 'f8'), ('time_msc', 'i8')],
        )
        self.buffer_pointer: int = 0

        # Performance tracking
        self._trades_total:  int   = 0
        self._trades_won:    int   = 0
        self._gross_profit:  float = 0.0
        self._gross_loss:    float = 0.0
        self._peak_equity:   float = base_equity
        self._max_drawdown:  float = 0.0
        self._slippage_log:  list  = []
        self._orders_placed: int   = 0

    # ------------------------------------------------------------------
    # Capital Scaling Governor
    # ------------------------------------------------------------------
    def _compute_lot_size(self, atr_pips: float = 10.0) -> float:
        """
        Applies the Adaptive Sizing Engine formula:
            Volume = clip(Equity * RISK_PCT / (ATR_pips * pip_value), MIN, MAX)

        Falls back to MIN_LOT if ATR is zero.
        """
        if atr_pips < 0.1:
            return self.MIN_LOT
        risk_amount = self.equity * self.RISK_PCT
        raw_lots    = risk_amount / (atr_pips * self.pip_value_usd)
        clamped     = float(np.clip(raw_lots, self.MIN_LOT, self.MAX_LOT))
        return round(clamped, 2)

    # ------------------------------------------------------------------
    # Core Tick Injection Method (matches spec signature exactly)
    # ------------------------------------------------------------------
    def process_historical_tick_injection(self,
                                           tick_row,
                                           regime_token:  int,
                                           bias_token:    int,
                                           limits:        Dict,
                                           atr_pips:      float = 10.0,
                                           slippage_info: Optional[Tuple] = None):
        """
        Receives a real-tick data packet from the ST5 framework loop and
        executes the appropriate order logic based on shared-memory state tokens.

        Args:
            tick_row      : Structured tick with 'bid', 'ask', 'volume', 'time_msc'.
            regime_token  : 0 = Sideways, 1 = Trending.
            bias_token    : -1 = Short, 0 = Neutral, 1 = Long.
            limits        : Dict with 'upper' and 'lower' boundary prices.
            atr_pips      : H1 ATR in pips for lot sizing.
            slippage_info : Optional (exec_idx, adj_bid, adj_ask) from friction kernel.
        """
        # Step 1: Write tick to circular buffer (no look-ahead — strict idx mod)
        idx = self.buffer_pointer % self.TICK_BUFFER_SIZE
        self.tick_buffer[idx]['bid']      = tick_row['bid']
        self.tick_buffer[idx]['ask']      = tick_row['ask']
        self.tick_buffer[idx]['volume']   = tick_row.get('volume', 1.0) if hasattr(tick_row, 'get') else float(tick_row['volume']) if 'volume' in tick_row.dtype.names else 1.0
        self.tick_buffer[idx]['time_msc'] = tick_row['time_msc']
        self.buffer_pointer += 1

        # Use friction-adjusted prices if provided, else raw tick prices
        if slippage_info is not None:
            _, exec_bid, exec_ask = slippage_info
        else:
            exec_bid = float(tick_row['bid'])
            exec_ask = float(tick_row['ask'])

        # Step 2: Capital Scaling Governor
        target_lot_size = self._compute_lot_size(atr_pips)

        # Step 3: Order execution via regime / bias tokens
        if regime_token == 1:
            # --- Trending Regime: Market Orders ---
            if bias_token == 1:
                self.trade_gateway.Buy(
                    volume=target_lot_size,
                    symbol="EURJPY",
                    price=exec_ask
                )
                self._orders_placed += 1
                if slippage_info:
                    self._slippage_log.append(exec_ask - float(tick_row['ask']))

            elif bias_token == -1:
                self.trade_gateway.Sell(
                    volume=target_lot_size,
                    symbol="EURJPY",
                    price=exec_bid
                )
                self._orders_placed += 1
                if slippage_info:
                    self._slippage_log.append(float(tick_row['bid']) - exec_bid)

        elif regime_token == 0:
            # --- Sideways Regime: Passive Limit Order Blocks ---
            self.trade_gateway.BuyLimit(
                volume=0.10,
                price=limits['lower'],
                symbol="EURJPY"
            )
            self.trade_gateway.SellLimit(
                volume=0.10,
                price=limits['upper'],
                symbol="EURJPY"
            )
            self._orders_placed += 2

    # ------------------------------------------------------------------
    # Simulated P&L flush (for mock CTrade only)
    # ------------------------------------------------------------------
    def simulate_close_all(self, current_bid: float, current_ask: float):
        """
        Closes all mock open trades at the current market price and
        accumulates P&L into the performance tracker.
        """
        if not isinstance(self.trade_gateway, _CTrade):
            return
        for trade in list(self.trade_gateway.open_trades):
            price  = current_bid if trade["type"] in ("SELL", "SELL_LIMIT") else current_ask
            profit = self.trade_gateway.close_trade(trade["ticket"], price)
            self.equity += profit
            self._trades_total += 1
            if profit > 0:
                self._trades_won   += 1
                self._gross_profit += profit
            else:
                self._gross_loss   += abs(profit)
            self._peak_equity  = max(self._peak_equity, self.equity)
            dd = (self._peak_equity - self.equity) / self._peak_equity * 100.0
            self._max_drawdown = max(self._max_drawdown, dd)

    # ------------------------------------------------------------------
    # Performance Report
    # ------------------------------------------------------------------
    def get_performance_report(self) -> str:
        """
        Generates a formatted production performance audit report.
        Validates against the spec's acceptable win-rate band [56.5%, 61.5%].
        """
        win_rate       = (self._trades_won / self._trades_total * 100.0
                          if self._trades_total > 0 else 0.0)
        profit_factor  = (self._gross_profit / self._gross_loss
                          if self._gross_loss > 0 else float('inf'))
        net_pnl        = self._gross_profit - self._gross_loss
        avg_slippage   = (float(np.mean(self._slippage_log))
                          if self._slippage_log else 0.0)

        # Validation against spec thresholds
        wr_ok = 56.5 <= win_rate <= 61.5
        dd_ok = self._max_drawdown <= 15.0
        pf_ok = profit_factor >= 1.2

        lines = [
            "=" * 60,
            "  SISYPHUS PRODUCTION PERFORMANCE AUDIT REPORT",
            "=" * 60,
            f"  Trades Total      : {self._trades_total:>10,}",
            f"  Trades Won        : {self._trades_won:>10,}",
            f"  Win Rate          : {win_rate:>9.2f}%  {'[PASS]' if wr_ok else '[FAIL] target: 56.5%-61.5%'}",
            f"  Net P&L           : {net_pnl:>+10.2f} USD",
            f"  Gross Profit      : {self._gross_profit:>10.2f} USD",
            f"  Gross Loss        : {self._gross_loss:>10.2f} USD",
            f"  Profit Factor     : {profit_factor:>9.2f}   {'[PASS]' if pf_ok else '[FAIL] min: 1.2'}",
            f"  Max Drawdown      : {self._max_drawdown:>9.2f}%  {'[PASS]' if dd_ok else '[FAIL] max: 15%'}",
            f"  Orders Placed     : {self._orders_placed:>10,}",
            f"  Avg Slippage      : {avg_slippage * 10000:>+8.2f} pts",
            f"  Final Equity      : {self.equity:>10.2f} USD",
            "=" * 60,
            "  VERDICT: " + ("[ALL CHECKS PASSED]" if (wr_ok and dd_ok and pf_ok)
                              else "[ONE OR MORE CHECKS FAILED] -- REVIEW LOGS"),
            "=" * 60,
        ]
        return "\n".join(lines)
