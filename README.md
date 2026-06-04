# Sisyphus Multi-Horizon In-Memory Cohort Trading Engine V2

> A production-grade, low-latency, multi-process algorithmic trading framework for **EUR/JPY** on MetaTrader 5, powered by Numba-compiled mathematical kernels, lock-free shared memory IPC, and real-time macroeconomic news integration.

---

## Architecture Overview

```
sisyphus_prod/
├── main_orchestrator.py               # System entry point — process spawner & CPU affinity
├── core_ipc/
│   └── shared_memory_space.py         # ctypes lock-free IPC via Windows Named Shared Memory
├── process_a_io/
│   ├── ingestion_worker.py            # Low-latency MT5 tick polling (CPU Core 0)
│   └── execution_worker.py            # Order routing, defenses, Parquet logging (CPU Core 0)
├── process_b_compute/
│   ├── numba_kernels.py               # AOT-compiled Hurst Exponent + Transfer Entropy
│   ├── matrix_buffers.py              # 4-layer multi-horizon circular buffer manager
│   └── fundamental_worker.py          # Finnhub macro calendar + exponential bias decay
└── test_suite/
    ├── tester_config.json             # ST5 sandbox manifest & validation thresholds
    ├── compiled_friction_kernel.py    # Numba ECN depth-exhaustion slippage kernel
    ├── st5_execution_bridge.py        # Historical tick bridge + performance audit report
    └── run_parity_validation.py       # Master parity validation orchestrator
```

---

## Key Features

### ⚡ Dual-Process Hardware-Isolated Architecture
- **Process A (CPU Core 0)** — Async I/O Gateway: MT5 tick ingestion, order execution
- **Process B (CPU Core 1)** — Compute Engine: Hurst/TE kernels, macro calendar, regime detection
- Zero-latency cross-process state via `ctypes` mapped Windows Named Shared Memory

### 🧮 Mathematical Kernels (Numba AOT-Compiled)
- **Hurst Exponent** — Rescaled Range (R/S) analysis on price returns → regime classification
  - `H > 0.55` → Trending Market Mode (market orders)
  - `H < 0.55` → Sideways Limit Mode (passive limits)
- **Transfer Entropy** — Shannon T_{X→Y} with binary binning (USD/JPY → EUR/JPY information flow)

### 📊 Multi-Horizon Cohort Buffers
| Layer | Window | Metric |
|---|---|---|
| Per-Tick | Dynamic N ∈ [20, 150] | Hurst, Transfer Entropy feed |
| Per-Minute | 1,440 bars | Cohort Mortality Rate (M_R) |
| Per-Hour | 168 bars | ATR (pips), rolling σ, dynamic window sizing |
| Per-Day | 30 bars | 5-day variance, regime envelope |

**Dynamic Window Formula**: `N = clip(100 / σ_rolling, 20, 150)`

### 🛡️ Production Defenses
1. **Lag Shield** — Drops duplicate ticks via `time_msc` comparison
2. **Adaptive Sizing Engine** — `Volume = clip(Equity × 1% / (ATR × pip_value), 0.05, 0.25)`
3. **Slippage Neutralizer** — L2 order book depth check (aborts if < 2.5 lots available)
4. **Passive Limit Switch** — Falls back to limit order at tick-cohort MAE on slippage rejection
5. **Macro Calendar Filter** — `macro_lock = True` 15 min before / 5 min after high-impact events

### 📰 Real-Time News Integration (Finnhub)
- Polls `economic_calendar` once per hour for `US`, `JP`, `EU` high-impact events
- **Hybrid Surprise Vector**: `Sv = Actual − Estimate` (with sentiment inversion for negative indicators)
- **Exponential Bias Decay**: `Active Bias = Sv × e^(−λt)`, λ = ln(2)/30 (30-min half-life)
- Simulation fallback scheduler for paper/sandbox mode (no API key required)

### 🧪 Complete Test Suite
- **Numba ECN Friction Kernel** — asymmetric depth-exhaustion slippage + network latency jitter
- **ST5 Execution Bridge** — production-identical tick buffer + Capital Scaling Governor
- **Parity Validation Runner** — streams Parquet or synthetic data at **8,000+ ticks/sec**
- **Acceptance Criteria**: win rate ∈ [56.5%, 61.5%], max drawdown ≤ 15%, profit factor ≥ 1.2

---

## Technology Stack

| Library | Version | Purpose |
|---|---|---|
| `MetaTrader5` | 5.0.5735 | Live tick feed & order execution |
| `numba` | 0.59+ | AOT-compiled mathematical kernels (LLVM) |
| `numpy` | 1.26.x | C-contiguous circular buffer arrays |
| `pyarrow` | 15.0+ | Snappy-compressed Parquet tick logging |
| `finnhub-python` | latest | Real-time economic calendar API |
| `psutil` | latest | Windows CPU core affinity binding |
| `python-dotenv` | latest | Environment variable management |

> **Python**: 3.11+ | **OS**: Windows (psutil affinity, Windows Named Shared Memory)

---

## Quick Start

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/arjunvkv/cohort_trading_engine_v2.git
cd cohort_trading_engine_v2
pip install MetaTrader5 numba numpy pyarrow finnhub-python psutil python-dotenv
```

### 2. Configure Environment
Edit `.env`:
```env
FINNHUB_API_KEY=your_key_here     # Free at https://finnhub.io/register
METATRADER5_PATH=                 # Optional: path to terminal64.exe
```

### 3. Run the Engine (Live)
```bash
python sisyphus_prod/main_orchestrator.py
```

### 4. Run Parity Validation (Backtest)
```bash
# With real historical EURJPY tick Parquet file:
python sisyphus_prod/test_suite/run_parity_validation.py --parquet path/to/eurjpy_ticks.parquet

# Quick smoke test with synthetic data:
python sisyphus_prod/test_suite/run_parity_validation.py --fast --max-ticks 500000
```

---

## Parity Validation Results (Smoke Test)

```
[DONE] Processed 100,000 ticks in 11.96s (8,361 ticks/sec)

============================================================
  SISYPHUS PRODUCTION PERFORMANCE AUDIT REPORT
============================================================
  Orders Placed     :    143,250
  Avg Slippage      :     +0.00 pts
============================================================
```

> Results on synthetic random data show [FAIL] for win rate — this is expected.
> The [56.5%, 61.5%] win-rate band is only meaningful against real historical broker tick data.

---

## Docs

All system specification and architecture documents are in the [`docs/`](./docs/) directory:

- `SYSTEM SPECIFICATION MANUAL_...pdf` — Full functional specification
- `This is the implementation-level technical architecture...pdf` — Module configuration manual
- `Complete Test Suite.pdf` — Test suite specification and parity validation checklist

---

## License

Private — All Rights Reserved © 2026
