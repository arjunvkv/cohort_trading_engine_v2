"""
Module 3: process_b_compute/matrix_buffers.py
=============================================
Sisyphus Multi-Horizon In-Memory Cohort Trading Engine
------------------------------------------------------
Memory-resident, C-contiguous NumPy circular buffer manager.

Maintains four time-horizon cohort storage frames:
    Layer 1 (Per-Tick)   : Dynamic window N ∈ [20, 150], sized by volatility.
    Layer 2 (Per-Minute) : Rolling M1 window for Cohort Mortality Rate (M_R).
    Layer 3 (Per-Hour)   : 24-hour rolling buffer → ATR, session HurstExponent.
    Layer 4 (Per-Day)    : 5-day rolling variance for regime classification.

Dynamic window sizing (Anti-Overfitting Loop):
    N = int(clip(BASELINE / σ_rolling, 20, 150))
    Where σ_rolling is the hourly-cohort rolling standard deviation.

Cohort Mortality Rate (M_R):
    Evaluates the frequency at which virtual long/short micro-pairs
    intersect their upper/lower bounds inside the per-minute matrix slice,
    providing a noise-rejection filter for regime decisions.

    M_R = count(|price - entry| >= threshold) / total_virtual_pairs

ATR (Average True Range):
    ATR_H1 = mean(|close[t] - close[t-1]| * pip_factor) over hourly window
"""

import numpy as np
import logging
from typing import Tuple

logger = logging.getLogger("MatrixBuffers")

# ---------------------------------------------------------------------------
# Configuration Constants
# ---------------------------------------------------------------------------
TICK_BUFFER_MAX      = 150       # Hard maximum for per-tick layer
TICK_BUFFER_MIN      = 20        # Hard minimum for per-tick layer
TICK_BASELINE        = 100       # Baseline for dynamic window formula
MINUTE_BUFFER_SIZE   = 1440      # 1440 minutes = 24 hours
HOUR_BUFFER_SIZE     = 168       # 168 hours = 7 days
DAY_BUFFER_SIZE      = 30        # 30 trading days

PIP_FACTOR_EURJPY    = 0.01      # EUR/JPY pip = 2nd decimal place
MORTALITY_THRESHOLD  = 0.0010    # 1.0 pip = mortality threshold in price units

DTYPE_OHLCV = np.dtype([
    ('open',     np.float64),
    ('high',     np.float64),
    ('low',      np.float64),
    ('close',    np.float64),
    ('volume',   np.float64),
    ('time_msc', np.int64),
])


# ---------------------------------------------------------------------------
# Helper: rolling standard deviation on a 1-D float64 array
# ---------------------------------------------------------------------------
def _rolling_std(arr: np.ndarray, window: int) -> float:
    """
    Calculates the population standard deviation of the last `window`
    elements of arr.  Returns 1.0 if insufficient data to avoid division
    by zero in the dynamic window formula.
    """
    if len(arr) < 2:
        return 1.0
    n   = min(window, len(arr))
    seg = arr[-n:]
    return float(np.std(seg)) if n > 1 else 1.0


# ---------------------------------------------------------------------------
# Layer 1 — Per-Tick Cohort
# ---------------------------------------------------------------------------
class TickCohort:
    """
    C-contiguous circular buffer for raw bid/ask ticks.

    Dynamic window (N) is recomputed each time a new hour-layer σ is
    available, compressing the window during high-volatility bursts and
    expanding it during quiet sessions.
    """

    def __init__(self):
        self._buffer: np.ndarray = np.zeros(TICK_BUFFER_MAX, dtype=np.dtype([
            ('bid',      np.float64),
            ('ask',      np.float64),
            ('volume',   np.float64),
            ('time_msc', np.int64),
        ]), order='C')
        self._write_ptr: int = 0
        self._count:     int = 0
        self.current_N:  int = TICK_BASELINE   # active window size

    def push(self, bid: float, ask: float, volume: float, time_msc: int):
        """Appends a new tick to the circular buffer."""
        idx = self._write_ptr % TICK_BUFFER_MAX
        self._buffer[idx]['bid']      = bid
        self._buffer[idx]['ask']      = ask
        self._buffer[idx]['volume']   = volume
        self._buffer[idx]['time_msc'] = time_msc
        self._write_ptr += 1
        if self._count < TICK_BUFFER_MAX:
            self._count += 1

    def update_window(self, sigma_rolling: float):
        """
        Recomputes active window size N using the dynamic formula:
            N = int(clip(BASELINE / σ, TICK_MIN, TICK_MAX))
        """
        if sigma_rolling < 1e-9:
            sigma_rolling = 1e-9
        N = int(np.clip(TICK_BASELINE / sigma_rolling, TICK_BUFFER_MIN, TICK_BUFFER_MAX))
        self.current_N = N
        logger.debug(f"[TickCohort] Dynamic window updated → N={N} (σ={sigma_rolling:.6f})")

    def get_window(self) -> np.ndarray:
        """
        Returns the most recent current_N ticks as a contiguous view.
        """
        n = min(self.current_N, self._count)
        if n == 0:
            return self._buffer[:0]
        end   = self._write_ptr % TICK_BUFFER_MAX
        start = (self._write_ptr - n) % TICK_BUFFER_MAX
        if start < end:
            return self._buffer[start:end].copy()
        else:
            return np.concatenate([self._buffer[start:], self._buffer[:end]])

    def get_mid_prices(self) -> np.ndarray:
        """Returns the mid-price series (bid+ask)/2 for the active window."""
        window = self.get_window()
        if len(window) == 0:
            return np.array([], dtype=np.float64)
        return ((window['bid'] + window['ask']) / 2.0).astype(np.float64)

    @property
    def size(self) -> int:
        return self._count


# ---------------------------------------------------------------------------
# Layer 2 — Per-Minute Cohort  (Cohort Mortality Rate)
# ---------------------------------------------------------------------------
class MinuteCohort:
    """
    Rolling M1 OHLCV buffer (up to MINUTE_BUFFER_SIZE candles).

    Core computation: Cohort Mortality Rate (M_R)
        M_R measures the fraction of virtual long/short micro-pair positions
        that breach the mortality threshold (1 pip) within the rolling slice.

        M_R = Σ_t [|mid[t] - mid[t-1]| >= MORTALITY_THRESHOLD] / n_pairs

    High M_R → noisy, choppy price action → filter out signals.
    Low  M_R → smooth directional flow     → allow regime signals through.
    """

    def __init__(self):
        self._buffer: np.ndarray = np.zeros(MINUTE_BUFFER_SIZE, dtype=DTYPE_OHLCV, order='C')
        self._write_ptr: int = 0
        self._count:     int = 0

    def push(self, ohlcv: Tuple[float, float, float, float, float, int]):
        """Appends an M1 OHLCV candle."""
        o, h, l, c, v, t = ohlcv
        idx = self._write_ptr % MINUTE_BUFFER_SIZE
        self._buffer[idx]['open']     = o
        self._buffer[idx]['high']     = h
        self._buffer[idx]['low']      = l
        self._buffer[idx]['close']    = c
        self._buffer[idx]['volume']   = v
        self._buffer[idx]['time_msc'] = t
        self._write_ptr += 1
        if self._count < MINUTE_BUFFER_SIZE:
            self._count += 1

    def get_closes(self, n: int = 60) -> np.ndarray:
        """Returns the last n close prices as float64."""
        n   = min(n, self._count)
        if n == 0:
            return np.array([], dtype=np.float64)
        end   = self._write_ptr % MINUTE_BUFFER_SIZE
        start = (self._write_ptr - n) % MINUTE_BUFFER_SIZE
        if start < end:
            return self._buffer[start:end]['close'].astype(np.float64)
        else:
            return np.concatenate([
                self._buffer[start:]['close'],
                self._buffer[:end]['close']
            ]).astype(np.float64)

    def compute_mortality_rate(self, window: int = 60) -> float:
        """
        Computes the Cohort Mortality Rate (M_R) over the last `window`
        M1 candles using virtual micro-pair execution drift.

        M_R = count(|close[t] - close[t-1]| >= MORTALITY_THRESHOLD) / (n - 1)

        Returns:
            float: M_R in [0.0, 1.0]. Returns 0.0 if insufficient data.
        """
        closes = self.get_closes(n=window + 1)
        if len(closes) < 2:
            return 0.0

        diffs   = np.abs(np.diff(closes))
        n_pairs = len(diffs)
        breaches = int(np.sum(diffs >= MORTALITY_THRESHOLD))
        m_r = breaches / n_pairs
        logger.debug(f"[MinuteCohort] M_R={m_r:.4f} ({breaches}/{n_pairs} breaches)")
        return m_r

    @property
    def size(self) -> int:
        return self._count


# ---------------------------------------------------------------------------
# Layer 3 — Per-Hour Cohort  (Session Liquidity / ATR / Hurst)
# ---------------------------------------------------------------------------
class HourCohort:
    """
    Rolling H1 OHLCV buffer (up to HOUR_BUFFER_SIZE bars = 7 days).

    Core computations:
        - Rolling σ  (standard deviation of close-to-close returns)
        - H1 ATR     (Average True Range in pip units)
    These feed the dynamic window sizing for the Per-Tick cohort and the
    Adaptive Sizing Engine lot-size calculator in the execution worker.
    """

    def __init__(self):
        self._buffer: np.ndarray = np.zeros(HOUR_BUFFER_SIZE, dtype=DTYPE_OHLCV, order='C')
        self._write_ptr: int = 0
        self._count:     int = 0

    def push(self, ohlcv: Tuple[float, float, float, float, float, int]):
        """Appends an H1 OHLCV candle."""
        o, h, l, c, v, t = ohlcv
        idx = self._write_ptr % HOUR_BUFFER_SIZE
        self._buffer[idx]['open']     = o
        self._buffer[idx]['high']     = h
        self._buffer[idx]['low']      = l
        self._buffer[idx]['close']    = c
        self._buffer[idx]['volume']   = v
        self._buffer[idx]['time_msc'] = t
        self._write_ptr += 1
        if self._count < HOUR_BUFFER_SIZE:
            self._count += 1

    def _get_slice(self, n: int, field: str) -> np.ndarray:
        """Helper: retrieve the last n values of a named OHLCV field."""
        n   = min(n, self._count)
        if n == 0:
            return np.array([], dtype=np.float64)
        end   = self._write_ptr % HOUR_BUFFER_SIZE
        start = (self._write_ptr - n) % HOUR_BUFFER_SIZE
        if start < end:
            return self._buffer[start:end][field].astype(np.float64)
        else:
            return np.concatenate([
                self._buffer[start:][field],
                self._buffer[:end][field]
            ]).astype(np.float64)

    def compute_rolling_sigma(self, window: int = 24) -> float:
        """
        Returns the population std-dev of hourly close-to-close returns
        over the last `window` H1 bars.  Used by TickCohort.update_window().
        """
        closes = self._get_slice(window + 1, 'close')
        if len(closes) < 2:
            return 1.0
        returns = np.diff(closes)
        sigma   = float(np.std(returns))
        return sigma if sigma > 1e-9 else 1.0

    def compute_atr(self, window: int = 14) -> float:
        """
        Computes Average True Range over the last `window` H1 bars in
        pip units (divides by PIP_FACTOR_EURJPY).

        ATR = mean(|close[t] - close[t-1]|) / pip_factor

        Returns:
            float: ATR in pip units. Returns 0.0 if insufficient data.
        """
        closes = self._get_slice(window + 1, 'close')
        if len(closes) < 2:
            return 0.0
        true_ranges = np.abs(np.diff(closes))
        atr_price   = float(np.mean(true_ranges[-window:]))
        atr_pips    = atr_price / PIP_FACTOR_EURJPY
        logger.debug(f"[HourCohort] ATR={atr_pips:.2f} pips")
        return atr_pips

    @property
    def size(self) -> int:
        return self._count


# ---------------------------------------------------------------------------
# Layer 4 — Per-Day Cohort  (Regime Classification)
# ---------------------------------------------------------------------------
class DayCohort:
    """
    Rolling daily OHLCV buffer (up to DAY_BUFFER_SIZE = 30 trading days).

    Core computation:
        - 5-day rolling variance of daily close-to-close returns
        - Provides the "macro volatility envelope" for regime detection.
    """

    def __init__(self):
        self._buffer: np.ndarray = np.zeros(DAY_BUFFER_SIZE, dtype=DTYPE_OHLCV, order='C')
        self._write_ptr: int = 0
        self._count:     int = 0

    def push(self, ohlcv: Tuple[float, float, float, float, float, int]):
        """Appends a D1 OHLCV candle."""
        o, h, l, c, v, t = ohlcv
        idx = self._write_ptr % DAY_BUFFER_SIZE
        self._buffer[idx]['open']     = o
        self._buffer[idx]['high']     = h
        self._buffer[idx]['low']      = l
        self._buffer[idx]['close']    = c
        self._buffer[idx]['volume']   = v
        self._buffer[idx]['time_msc'] = t
        self._write_ptr += 1
        if self._count < DAY_BUFFER_SIZE:
            self._count += 1

    def compute_5day_variance(self) -> float:
        """
        Returns the variance of 5-day close-to-close returns.
        Used as the macro volatility envelope for sideways/trending regime
        boundary calculations.
        """
        n   = min(6, self._count)   # need 6 closes to get 5 returns
        if n < 3:
            return 0.0
        end   = self._write_ptr % DAY_BUFFER_SIZE
        start = (self._write_ptr - n) % DAY_BUFFER_SIZE
        if start < end:
            closes = self._buffer[start:end]['close'].astype(np.float64)
        else:
            closes = np.concatenate([
                self._buffer[start:]['close'],
                self._buffer[:end]['close']
            ]).astype(np.float64)
        returns  = np.diff(closes)
        variance = float(np.var(returns))
        return variance

    @property
    def size(self) -> int:
        return self._count


# ---------------------------------------------------------------------------
# Facade: MultiHorizonBuffers
# ---------------------------------------------------------------------------
class MultiHorizonBuffers:
    """
    Unified access point for all four time-horizon cohort buffers.

    The compute engine (Process B) uses this class to:
        1. Append incoming tick/bar data to the correct layer.
        2. Query computed metrics (σ, ATR, M_R, N) for the shared memory state.
        3. Feed mid-price arrays to numba_kernels for Hurst/TE computation.

    Usage Example:
        buffers = MultiHorizonBuffers()

        # Each new tick:
        buffers.tick.push(bid, ask, volume, time_msc)

        # Each new M1 close:
        buffers.minute.push((o, h, l, c, v, t))
        m_r = buffers.minute.compute_mortality_rate()

        # Each new H1 close:
        buffers.hour.push((o, h, l, c, v, t))
        sigma = buffers.hour.compute_rolling_sigma()
        buffers.tick.update_window(sigma)        # re-size tick window
        atr   = buffers.hour.compute_atr()       # for lot sizing

        # Each new D1 close:
        buffers.day.push((o, h, l, c, v, t))
        var   = buffers.day.compute_5day_variance()
    """

    def __init__(self):
        self.tick   = TickCohort()
        self.minute = MinuteCohort()
        self.hour   = HourCohort()
        self.day    = DayCohort()
        logger.info("[MultiHorizonBuffers] All four cohort layers initialized.")

    def snapshot_metrics(self) -> dict:
        """
        Returns a dict of key computed metrics across all layers.
        Used for telemetry logging and shared memory state updates.
        """
        sigma   = self.hour.compute_rolling_sigma()
        atr     = self.hour.compute_atr()
        m_r     = self.minute.compute_mortality_rate()
        n       = self.tick.current_N
        var_5d  = self.day.compute_5day_variance()

        return {
            "tick_window_N":    n,
            "hour_sigma":       sigma,
            "atr_pips":         atr,
            "mortality_rate":   m_r,
            "day_variance_5d":  var_5d,
            "tick_count":       self.tick.size,
            "minute_count":     self.minute.size,
            "hour_count":       self.hour.size,
            "day_count":        self.day.size,
        }
