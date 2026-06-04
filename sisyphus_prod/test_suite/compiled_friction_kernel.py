"""
Test Suite Component 2: compiled_friction_kernel.py
====================================================
Sisyphus Multi-Horizon Cohort Trading Engine — Test Suite
---------------------------------------------------------
Numba-compiled ECN microstructure friction and queue simulation kernel.

Simulates the full order-book path from submission to execution:
    1. Network transmission latency  : base_delay + random jitter (ticks)
    2. ECN depth exhaustion slippage : excess lots × depth penalty
    3. Asymmetric spread slippage    : spread contribution on order size

These kernels process millions of historical ticks at microsecond speeds,
providing a realistic friction model without live broker connectivity.

Functions:
    calculate_asymmetric_slippage  : Depth-exhaustion slippage model
    run_ecn_friction_pass          : Full ECN routing simulation
    run_friction_batch             : Vectorised batch processor
"""

import numpy as np
from numba import njit, void, float64, int64


# ---------------------------------------------------------------------------
# Kernel 1: Asymmetric Slippage via ECN Order-Book Depth Exhaustion
# ---------------------------------------------------------------------------
@njit(fastmath=True, inline='always')
def calculate_asymmetric_slippage(order_lots: float,
                                   top_of_book_volume: float,
                                   spread_points: float) -> float:
    """
    Simulates ECN order-book depth exhaustion when our execution size
    surpasses available top-of-book liquidity.

    If order_lots <= top_of_book_volume → no slippage (full fill at top).
    Otherwise, excess lots sweep deeper price levels, incurring a
    proportional depth-exhaustion penalty plus a spread contribution.

    Slippage Formula:
        excess        = order_lots - top_of_book_volume
        slip_penalty  = (excess * 0.004) + (spread_points * 0.1)

    Args:
        order_lots           : Lot size of the outbound order.
        top_of_book_volume   : Available volume at the best bid/ask (lots).
        spread_points        : Current bid-ask spread in points.

    Returns:
        float: Slippage penalty in price points (added to ask / subtracted from bid).
    """
    if order_lots <= top_of_book_volume:
        return 0.0

    excess_lots      = order_lots - top_of_book_volume
    slippage_penalty = (excess_lots * 0.004) + (spread_points * 0.1)
    return slippage_penalty


# ---------------------------------------------------------------------------
# Kernel 2: Full ECN Queue / Latency Simulation
# ---------------------------------------------------------------------------
@njit(fastmath=True)
def run_ecn_friction_pass(tick_data_matrix,
                           current_pointer: int,
                           order_lots: float,
                           base_delay_ticks: int,
                           jitter_ticks: int):
    """
    Injects network routing latency and ECN queue jitter into an outbound
    order, returning the realistic execution index and slippage-adjusted
    bid/ask prices.

    Pipeline:
        1. Advance pointer by base_delay + random jitter → execution_idx
        2. Extract real bid/ask/volume at execution_idx
        3. Compute spread and apply asymmetric slippage model
        4. Return execution_idx, adjusted_bid, adjusted_ask

    Args:
        tick_data_matrix  : Structured NumPy array of ticks with fields
                            ['bid', 'ask', 'volume'].
        current_pointer   : Index of the tick triggering the order.
        order_lots        : Size of the outbound order in lots.
        base_delay_ticks  : Fixed network transmission delay in ticks.
        jitter_ticks      : Maximum random jitter amplitude (±).

    Returns:
        Tuple[int, float, float]:
            (execution_idx, slippage_adjusted_bid, slippage_adjusted_ask)
    """
    # Step 1: Project execution index forward with latency + jitter
    random_jitter = int(np.random.randint(0, 2 * jitter_ticks + 1)) - jitter_ticks
    execution_idx = current_pointer + base_delay_ticks + random_jitter

    # Clamp to valid matrix bounds
    max_idx = len(tick_data_matrix) - 1
    if execution_idx > max_idx:
        execution_idx = max_idx
    if execution_idx < 0:
        execution_idx = 0

    # Step 2: Read market snapshot at execution point
    real_bid  = tick_data_matrix[execution_idx]['bid']
    real_ask  = tick_data_matrix[execution_idx]['ask']
    l2_volume = tick_data_matrix[execution_idx]['volume']
    spread    = real_ask - real_bid

    # Step 3: Apply depth-exhaustion slippage
    slip = calculate_asymmetric_slippage(order_lots, l2_volume, spread)

    # Step 4: Return adjusted execution prices
    # Long  fills → ask is worse (higher) by slip
    # Short fills → bid is worse (lower)  by slip
    return execution_idx, real_bid - slip, real_ask + slip


# ---------------------------------------------------------------------------
# Batch Friction Runner (vectorised across a tick batch)
# ---------------------------------------------------------------------------
@njit(fastmath=True)
def run_friction_batch(tick_data_matrix,
                        order_indices,
                        order_lots_arr,
                        base_delay_ticks: int,
                        jitter_ticks: int,
                        out_exec_idx,
                        out_exec_bid,
                        out_exec_ask):
    """
    Applies run_ecn_friction_pass to an array of order submission indices,
    writing results into pre-allocated output arrays for zero-copy efficiency.

    Args:
        tick_data_matrix  : Full tick data array.
        order_indices     : int64 array of tick indices where orders are placed.
        order_lots_arr    : float64 array of lot sizes per order.
        base_delay_ticks  : Fixed latency in ticks.
        jitter_ticks      : Jitter amplitude in ticks.
        out_exec_idx      : Output int64 array for execution indices.
        out_exec_bid      : Output float64 array for adjusted bid prices.
        out_exec_ask      : Output float64 array for adjusted ask prices.
    """
    n = len(order_indices)
    for i in range(n):
        ptr  = int(order_indices[i])
        lots = order_lots_arr[i]
        exec_idx, adj_bid, adj_ask = run_ecn_friction_pass(
            tick_data_matrix, ptr, lots, base_delay_ticks, jitter_ticks
        )
        out_exec_idx[i] = exec_idx
        out_exec_bid[i] = adj_bid
        out_exec_ask[i] = adj_ask


# ---------------------------------------------------------------------------
# Warmup: force compilation at import time
# ---------------------------------------------------------------------------
def _warmup():
    dtype = np.dtype([('bid', np.float64), ('ask', np.float64), ('volume', np.float64)])
    dummy = np.array([(155.0, 155.01, 1.5)] * 20, dtype=dtype)
    run_ecn_friction_pass(dummy, 5, 0.25, 5, 2)

    order_idx = np.array([0, 5, 10], dtype=np.int64)
    order_lots = np.array([0.25, 0.25, 0.25], dtype=np.float64)
    out_idx = np.zeros(3, dtype=np.int64)
    out_bid = np.zeros(3, dtype=np.float64)
    out_ask = np.zeros(3, dtype=np.float64)
    run_friction_batch(dummy, order_idx, order_lots, 5, 2, out_idx, out_bid, out_ask)


_warmup()
