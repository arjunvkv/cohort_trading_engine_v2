import os
import sys
import time
import logging
import psutil
import datetime
import pyarrow as pa
import pyarrow.parquet as pq
import MetaTrader5 as mt5
from dotenv import load_dotenv

# Ensure we can import from the parent directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from sisyphus_prod.core_ipc.shared_memory_space import get_shared_memory, get_layout_from_buffer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ExecutionWorker")

# Load environment configuration
load_dotenv()

LOG_DIR = r"c:\Trading\Cohort_Trading_Engine_V2\sisyphus_logs"

# Define Parquet Schema for transactions
parquet_schema = pa.schema([
    ('timestamp_msc', pa.int64()),
    ('symbol', pa.string()),
    ('order_ticket', pa.int64()),
    ('execution_type', pa.string()), # MARKET, LIMIT_MAE, LIMIT_SIDEWAYS, CLOSE, CANCEL
    ('side', pa.string()),           # BUY, SELL
    ('price', pa.float64()),
    ('volume', pa.float64()),
    ('atr', pa.float64()),
    ('equity', pa.float64()),
    ('status', pa.string()),         # DONE, REJECTED, FAILED
    ('deviation', pa.int32()),
    ('error_message', pa.string()),
])

def set_cpu_affinity(core_id):
    """
    Binds the current process strictly to a CPU core on Windows Server.
    """
    try:
        p = psutil.Process()
        available_cores = list(range(psutil.cpu_count()))
        if core_id in available_cores:
            p.cpu_affinity([core_id])
            logger.info(f"CPU affinity bound strictly to Core {core_id}")
        else:
            logger.warning(f"Core {core_id} not available. Available cores: {available_cores}")
    except Exception as e:
        logger.error(f"Failed to set CPU affinity: {e}")

def init_mt5():
    """
    Initializes MetaTrader 5 gateway using specified path or system defaults.
    """
    path = os.getenv("METATRADER5_PATH")
    if path:
        initialized = mt5.initialize(path=path)
    else:
        initialized = mt5.initialize()
        
    if not initialized:
        logger.error(f"Failed to initialize MT5: {mt5.last_error()}")
        return False
    logger.info("MT5 initialized successfully")
    return True

def subscribe_market_depth(symbols):
    """
    Subscribes to L2 market depth (order book) for the specified symbols.
    """
    for symbol in symbols:
        added = mt5.market_book_add(symbol)
        if not added:
            logger.warning(f"Could not subscribe to market depth (L2) for {symbol}: {mt5.last_error()}")
        else:
            logger.info(f"Subscribed to market depth (L2) for {symbol}")

def unsubscribe_market_depth(symbols):
    """
    Unsubscribes from L2 market depth.
    """
    for symbol in symbols:
        mt5.market_book_release(symbol)

def precise_sleep(duration_seconds):
    """
    Precise sleep for sub-millisecond durations using a hybrid sleep/busy-wait loop.
    Yields CPU time using sleep(0) when possible, then busy-waits the remaining fraction.
    """
    start = time.perf_counter()
    while (time.perf_counter() - start) < duration_seconds:
        remaining = duration_seconds - (time.perf_counter() - start)
        if remaining > 0.0001:
            time.sleep(0)

def log_order_parquet(data_dict):
    """
    Logs transaction data to daily Snappy-compressed Parquet files using pyarrow.
    Thread-safe and process-safe under single-writer pattern.
    """
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        today = datetime.date.today().strftime("%Y%m%d")
        filepath = os.path.join(LOG_DIR, f"orders_{today}.parquet")
        
        batch = pa.RecordBatch.from_pydict({k: [v] for k, v in data_dict.items()}, schema=parquet_schema)
        new_table = pa.Table.from_batches([batch])
        
        if os.path.exists(filepath):
            try:
                existing_table = pq.read_table(filepath)
                table = pa.concat_tables([existing_table, new_table])
            except Exception:
                table = new_table
        else:
            table = new_table
            
        pq.write_table(table, filepath, compression='snappy')
    except Exception as e:
        logger.error(f"Failed to write transaction log to Parquet: {e}")

def get_symbol_positions(symbol):
    positions = mt5.positions_get(symbol=symbol)
    if positions is None:
        return []
    return list(positions)

def get_symbol_orders(symbol):
    orders = mt5.orders_get(symbol=symbol)
    if orders is None:
        return []
    return list(orders)

def get_pip_value(symbol):
    """
    Computes Pip Value for 1.0 lot dynamically from MT5 symbol specifications.
    """
    info = mt5.symbol_info(symbol)
    if info is None:
        return 1.0
    
    # Determine pip size (0.01 for JPY pairs, 0.0001 for others)
    if symbol.endswith("JPY") or "JPY" in symbol:
        pip_size = 0.01
    else:
        pip_size = 0.0001
        
    tick_size = info.trade_tick_size
    tick_value = info.trade_tick_value
    
    if tick_size == 0 or tick_size is None:
        tick_size = info.point
        
    if tick_size == 0 or tick_size is None or tick_value is None:
        return 1.0
        
    # Pip Value = tick_value * (pip_size / tick_size)
    return tick_value * (pip_size / tick_size)

def get_filling_type(symbol):
    """
    Detects broker-supported trade filling types for a symbol to avoid execution rejections.
    """
    info = mt5.symbol_info(symbol)
    if info is None:
        return mt5.ORDER_FILLING_FOK
    
    filling_mode = info.filling_mode
    if filling_mode & mt5.SYMBOL_FILLING_FOK:
        return mt5.ORDER_FILLING_FOK
    elif filling_mode & mt5.SYMBOL_FILLING_IOC:
        return mt5.ORDER_FILLING_IOC
    else:
        return mt5.ORDER_FILLING_RETURN

def clip_lot_size(volume_lots):
    """
    Clips volume lots between 0.05 and 0.25 according to capital scaling boundaries.
    """
    return max(0.05, min(0.25, round(volume_lots, 2)))

def calculate_mae_price(buffer_array, write_idx, count, order_type, fallback_price):
    """
    Calculates Maximum Adverse Excursion (MAE) coordinate from active tick cohort.
    For Buy Limits: lowest bid price.
    For Sell Limits: highest ask price.
    """
    num_ticks = min(count, 150) # Look back at most 150 ticks (active cohort depth)
    if num_ticks == 0:
        return fallback_price
        
    bids = []
    asks = []
    for i in range(num_ticks):
        idx = (write_idx - 1 - i) % 1000
        tick = buffer_array[idx]
        bids.append(tick.bid)
        asks.append(tick.ask)
        
    if order_type == mt5.ORDER_TYPE_BUY_LIMIT:
        return min(bids)
    else:
        return max(asks)

def send_order(symbol, action, order_type, price, volume, deviation=12):
    """
    Wraps MT5 order submission.
    """
    request = {
        "action": action,
        "symbol": symbol,
        "volume": volume,
        "type": order_type,
        "price": price,
        "deviation": deviation,
        "magic": 991002,
        "comment": "Sisyphus Process A Execution",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": get_filling_type(symbol),
    }
    result = mt5.order_send(request)
    return result

def close_position(position):
    """
    Sends opposite order to close an existing MT5 position.
    """
    symbol = position.symbol
    ticket = position.ticket
    volume = position.volume
    pos_type = position.type
    
    if pos_type == mt5.POSITION_TYPE_BUY:
        order_type = mt5.ORDER_TYPE_SELL
        price = mt5.symbol_info_tick(symbol).bid
    else:
        order_type = mt5.ORDER_TYPE_BUY
        price = mt5.symbol_info_tick(symbol).ask
        
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": volume,
        "type": order_type,
        "position": ticket,
        "price": price,
        "deviation": 12,
        "magic": 991002,
        "comment": "Sisyphus Close Position",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": get_filling_type(symbol),
    }
    return mt5.order_send(request)

def cancel_order(ticket):
    """
    Cancels a pending limit order.
    """
    request = {
        "action": mt5.TRADE_ACTION_REMOVE,
        "order": ticket,
    }
    return mt5.order_send(request)

def log_result(symbol, execution_type, order_type, volume, price, result, atr):
    """
    Builds data dictionary and appends to the pyarrow Parquet logger.
    """
    timestamp_msc = int(time.time() * 1000)
    order_ticket = result.order if (result and hasattr(result, 'order')) else 0
    status = "DONE" if (result and result.retcode == mt5.TRADE_RETCODE_DONE) else "REJECTED"
    error_msg = ""
    if not result:
        status = "FAILED"
        error_msg = "No response from MT5 API"
    elif result.retcode != mt5.TRADE_RETCODE_DONE:
        error_msg = f"Retcode: {result.retcode}, Comment: {result.comment}"
        
    side = "BUY" if order_type in [mt5.ORDER_TYPE_BUY, mt5.ORDER_TYPE_BUY_LIMIT, mt5.POSITION_TYPE_BUY] else "SELL"
    
    # Query current account equity
    acc_info = mt5.account_info()
    equity = acc_info.equity if acc_info else 0.0
        
    dev = 12 if execution_type == "MARKET" else 0
    
    log_data = {
        'timestamp_msc': timestamp_msc,
        'symbol': symbol,
        'order_ticket': order_ticket,
        'execution_type': execution_type,
        'side': side,
        'price': float(price),
        'volume': float(volume),
        'atr': float(atr),
        'equity': float(equity),
        'status': status,
        'deviation': int(dev),
        'error_message': error_msg,
    }
    
    log_order_parquet(log_data)
    logger.info(f"Logged: {execution_type} | {symbol} | {side} | {volume} @ {price} | Status: {status} | Err: {error_msg}")

def process_symbol_trading(symbol, layout):
    """
    State machine implementing Regime Transitions and order delivery for a symbol.
    """
    symbol_lower = symbol.lower().replace("/", "").replace("_", "")
    try:
        state = getattr(layout, symbol_lower)
        buffer_array = getattr(layout, f"{symbol_lower}_buffer")
        write_idx = getattr(layout, f"{symbol_lower}_write_idx")
        count = getattr(layout, f"{symbol_lower}_count")
    except AttributeError:
        return

    # Read active memory segment variables
    regime_mode = state.regime_mode
    bias_direction = state.bias_direction
    macro_lock = state.macro_lock or state.macro_volatility_lock
    upper_limit = state.upper_limit
    lower_limit = state.lower_limit
    target_lot_size = state.target_lot_size
    atr_hourly = state.atr_hourly

    positions = get_symbol_positions(symbol)
    orders = get_symbol_orders(symbol)

    # 1. Macro Calendar Lock (Safety Hibernation)
    if macro_lock:
        # Hibernation protocol: instantly cancel orders and close positions
        for pos in positions:
            res = close_position(pos)
            log_result(symbol, "CLOSE", pos.type, pos.volume, pos.price_open, res, atr_hourly)
        for ord in orders:
            res = cancel_order(ord.ticket)
            log_result(symbol, "CANCEL", ord.type, ord.volume_initial, ord.price_open, res, atr_hourly)
        return

    # 2. Trending Regime (REGIME_1)
    if regime_mode == 1:
        # Cancel any active sideways limit orders
        for ord in orders:
            if ord.type in [mt5.ORDER_TYPE_BUY_LIMIT, mt5.ORDER_TYPE_SELL_LIMIT]:
                # If they do not align with trending bias
                if bias_direction == 1 and ord.type == mt5.ORDER_TYPE_SELL_LIMIT:
                    res = cancel_order(ord.ticket)
                    log_result(symbol, "CANCEL", ord.type, ord.volume_initial, ord.price_open, res, atr_hourly)
                elif bias_direction == -1 and ord.type == mt5.ORDER_TYPE_BUY_LIMIT:
                    res = cancel_order(ord.ticket)
                    log_result(symbol, "CANCEL", ord.type, ord.volume_initial, ord.price_open, res, atr_hourly)
                elif bias_direction == 0:
                    res = cancel_order(ord.ticket)
                    log_result(symbol, "CANCEL", ord.type, ord.volume_initial, ord.price_open, res, atr_hourly)

        if bias_direction == 1: # Long Only
            # Close active opposite (Sell) positions
            for pos in positions:
                if pos.type == mt5.POSITION_TYPE_SELL:
                    res = close_position(pos)
                    log_result(symbol, "CLOSE", pos.type, pos.volume, pos.price_open, res, atr_hourly)
            
            buy_positions = [p for p in positions if p.type == mt5.POSITION_TYPE_BUY]
            buy_orders = [o for o in orders if o.type == mt5.ORDER_TYPE_BUY_LIMIT]
            
            if not buy_positions and not buy_orders:
                # Adaptive Sizing Engine
                acc_info = mt5.account_info()
                equity = acc_info.equity if (acc_info and acc_info.equity > 0) else 25000.0
                
                pip_value = get_pip_value(symbol)
                # Fallback ATR in pips if not written by Process B
                atr_val = atr_hourly if atr_hourly > 0 else (15.0 if symbol.endswith("JPY") else 10.0)
                
                volume_lots = (equity * 0.01) / (atr_val * pip_value)
                volume_lots = clip_lot_size(volume_lots)
                
                # L2 Volume Check (Slippage Neutralizer)
                l2_volume_sufficient = True
                book = mt5.market_book_get(symbol)
                tick = mt5.symbol_info_tick(symbol)
                best_ask = tick.ask if tick else None
                
                if book is not None and len(book) > 0:
                    asks = [b for b in book if b.type in [mt5.BOOK_TYPE_SELL, mt5.BOOK_TYPE_SELL_LIMIT]]
                    if asks:
                        best_ask_book = min(asks, key=lambda x: x.price)
                        best_ask = best_ask_book.price
                        if volume_lots > best_ask_book.volume:
                            l2_volume_sufficient = False
                else:
                    if tick and tick.volume_real > 0 and volume_lots > tick.volume_real:
                        l2_volume_sufficient = False
                
                order_sent = False
                if l2_volume_sufficient and best_ask:
                    # Deploy Market Buy order
                    res = send_order(symbol, mt5.TRADE_ACTION_DEAL, mt5.ORDER_TYPE_BUY, best_ask, volume_lots, deviation=12)
                    if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                        log_result(symbol, "MARKET", mt5.ORDER_TYPE_BUY, volume_lots, best_ask, res, atr_hourly)
                        order_sent = True
                    else:
                        l2_volume_sufficient = False
                        
                if not l2_volume_sufficient and not order_sent:
                    # Fallback to Passive Limit Order (pullback MAE)
                    mae_price = calculate_mae_price(buffer_array, write_idx, count, mt5.ORDER_TYPE_BUY_LIMIT, best_ask or tick.ask)
                    res = send_order(symbol, mt5.TRADE_ACTION_PENDING, mt5.ORDER_TYPE_BUY_LIMIT, mae_price, volume_lots)
                    log_result(symbol, "LIMIT_MAE", mt5.ORDER_TYPE_BUY_LIMIT, volume_lots, mae_price, res, atr_hourly)

        elif bias_direction == -1: # Short Only
            # Close active opposite (Buy) positions
            for pos in positions:
                if pos.type == mt5.POSITION_TYPE_BUY:
                    res = close_position(pos)
                    log_result(symbol, "CLOSE", pos.type, pos.volume, pos.price_open, res, atr_hourly)
            
            sell_positions = [p for p in positions if p.type == mt5.POSITION_TYPE_SELL]
            sell_orders = [o for o in orders if o.type == mt5.ORDER_TYPE_SELL_LIMIT]
            
            if not sell_positions and not sell_orders:
                # Adaptive Sizing Engine
                acc_info = mt5.account_info()
                equity = acc_info.equity if (acc_info and acc_info.equity > 0) else 25000.0
                
                pip_value = get_pip_value(symbol)
                atr_val = atr_hourly if atr_hourly > 0 else (15.0 if symbol.endswith("JPY") else 10.0)
                
                volume_lots = (equity * 0.01) / (atr_val * pip_value)
                volume_lots = clip_lot_size(volume_lots)
                
                # L2 Volume Check (Slippage Neutralizer)
                l2_volume_sufficient = True
                book = mt5.market_book_get(symbol)
                tick = mt5.symbol_info_tick(symbol)
                best_bid = tick.bid if tick else None
                
                if book is not None and len(book) > 0:
                    bids = [b for b in book if b.type in [mt5.BOOK_TYPE_BUY, mt5.BOOK_TYPE_BUY_LIMIT]]
                    if bids:
                        best_bid_book = max(bids, key=lambda x: x.price)
                        best_bid = best_bid_book.price
                        if volume_lots > best_bid_book.volume:
                            l2_volume_sufficient = False
                else:
                    if tick and tick.volume_real > 0 and volume_lots > tick.volume_real:
                        l2_volume_sufficient = False
                
                order_sent = False
                if l2_volume_sufficient and best_bid:
                    # Deploy Market Sell order
                    res = send_order(symbol, mt5.TRADE_ACTION_DEAL, mt5.ORDER_TYPE_SELL, best_bid, volume_lots, deviation=12)
                    if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                        log_result(symbol, "MARKET", mt5.ORDER_TYPE_SELL, volume_lots, best_bid, res, atr_hourly)
                        order_sent = True
                    else:
                        l2_volume_sufficient = False
                        
                if not l2_volume_sufficient and not order_sent:
                    # Fallback to Passive Limit Order (pullback MAE)
                    mae_price = calculate_mae_price(buffer_array, write_idx, count, mt5.ORDER_TYPE_SELL_LIMIT, best_bid or tick.bid)
                    res = send_order(symbol, mt5.TRADE_ACTION_PENDING, mt5.ORDER_TYPE_SELL_LIMIT, mae_price, volume_lots)
                    log_result(symbol, "LIMIT_MAE", mt5.ORDER_TYPE_SELL_LIMIT, volume_lots, mae_price, res, atr_hourly)

        elif bias_direction == 0: # Neutral
            # Close all positions and cancel pending orders
            for pos in positions:
                res = close_position(pos)
                log_result(symbol, "CLOSE", pos.type, pos.volume, pos.price_open, res, atr_hourly)
            for ord in orders:
                res = cancel_order(ord.ticket)
                log_result(symbol, "CANCEL", ord.type, ord.volume_initial, ord.price_open, res, atr_hourly)

    # 3. Sideways Regime (REGIME_0)
    elif regime_mode == 0:
        # Cancel trailing stops & close active positions instantly
        for pos in positions:
            res = close_position(pos)
            log_result(symbol, "CLOSE", pos.type, pos.volume, pos.price_open, res, atr_hourly)
            
        # Place native, non-slipping exchange limit orders at upper_limit and lower_limit
        buy_limit_ord = None
        sell_limit_ord = None
        for ord in orders:
            if ord.type == mt5.ORDER_TYPE_BUY_LIMIT:
                buy_limit_ord = ord
            elif ord.type == mt5.ORDER_TYPE_SELL_LIMIT:
                sell_limit_ord = ord
                
        lot_size = target_lot_size if target_lot_size > 0 else 0.10
        
        # Check Buy Limit
        if buy_limit_ord:
            if abs(buy_limit_ord.price_open - lower_limit) > 0.0001 or abs(buy_limit_ord.volume_initial - lot_size) > 0.001:
                res = cancel_order(buy_limit_ord.ticket)
                log_result(symbol, "CANCEL", buy_limit_ord.type, buy_limit_ord.volume_initial, buy_limit_ord.price_open, res, atr_hourly)
                buy_limit_ord = None
                
        if not buy_limit_ord and lower_limit > 0:
            res = send_order(symbol, mt5.TRADE_ACTION_PENDING, mt5.ORDER_TYPE_BUY_LIMIT, lower_limit, lot_size)
            log_result(symbol, "LIMIT_SIDEWAYS", mt5.ORDER_TYPE_BUY_LIMIT, lot_size, lower_limit, res, atr_hourly)
            
        # Check Sell Limit
        if sell_limit_ord:
            if abs(sell_limit_ord.price_open - upper_limit) > 0.0001 or abs(sell_limit_ord.volume_initial - lot_size) > 0.001:
                res = cancel_order(sell_limit_ord.ticket)
                log_result(symbol, "CANCEL", sell_limit_ord.type, sell_limit_ord.volume_initial, sell_limit_ord.price_open, res, atr_hourly)
                sell_limit_ord = None
                
        if not sell_limit_ord and upper_limit > 0:
            res = send_order(symbol, mt5.TRADE_ACTION_PENDING, mt5.ORDER_TYPE_SELL_LIMIT, upper_limit, lot_size)
            log_result(symbol, "LIMIT_SIDEWAYS", mt5.ORDER_TYPE_SELL_LIMIT, lot_size, upper_limit, res, atr_hourly)

def main_monitoring_loop(layout):
    logger.info("Starting low-latency execution monitoring loop (500 microseconds)...")
    symbols = ["EURJPY", "USDJPY", "EURUSD"]
    subscribe_market_depth(symbols)
    
    interval_seconds = 0.0005 # 500 microseconds
    
    try:
        while True:
            loop_start = time.perf_counter()
            
            for symbol in symbols:
                try:
                    process_symbol_trading(symbol, layout)
                except Exception as e:
                    logger.error(f"Error processing {symbol}: {e}")
                    
            elapsed = time.perf_counter() - loop_start
            if elapsed < interval_seconds:
                precise_sleep(interval_seconds - elapsed)
    finally:
        unsubscribe_market_depth(symbols)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--core", type=int, default=0, help="CPU core ID for affinity binding")
    args = parser.parse_args()
    
    set_cpu_affinity(args.core)
    
    if not init_mt5():
        sys.exit(1)
        
    shm = None
    try:
        shm = get_shared_memory(create=False)
        logger.info("Attached to existing shared memory segment.")
    except Exception as e:
        logger.info(f"Could not attach, creating new shared memory segment: {e}")
        try:
            shm = get_shared_memory(create=True)
            logger.info("Shared memory segment created successfully.")
        except Exception as ex:
            logger.error(f"Failed to allocate shared memory segment: {ex}")
            mt5.shutdown()
            sys.exit(1)
            
    layout = get_layout_from_buffer(shm.buf)
    
    try:
        main_monitoring_loop(layout)
    except KeyboardInterrupt:
        logger.info("Execution worker stopped by user.")
    finally:
        if shm:
            shm.close()
        mt5.shutdown()
        logger.info("MT5 connection closed.")
