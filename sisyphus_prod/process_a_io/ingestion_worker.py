import asyncio
import os
import sys
import logging
import psutil
import MetaTrader5 as mt5
from dotenv import load_dotenv

# Ensure we can import from the parent directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from sisyphus_prod.core_ipc.shared_memory_space import get_shared_memory, get_layout_from_buffer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("IngestionWorker")

# Load environment configuration
load_dotenv()

def set_cpu_affinity(core_id):
    """
    Binds the current process strictly to a specific CPU core on Windows Server.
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

async def poll_symbol(symbol, layout):
    """
    Monitors MT5 symbol tick stream, filters duplicates (Lag Shield), 
    and appends valid ticks to the shared memory ring buffer.
    """
    logger.info(f"Starting low-latency ingestion loop for {symbol}...")
    prev_time_msc = 0
    
    # Standardize symbol field mapping (remove slashes/special characters)
    symbol_lower = symbol.lower().replace("/", "").replace("_", "")
    buffer_field = f"{symbol_lower}_buffer"
    write_idx_field = f"{symbol_lower}_write_idx"
    count_field = f"{symbol_lower}_count"
    
    try:
        buffer_array = getattr(layout, buffer_field)
    except AttributeError:
        logger.error(f"Symbol {symbol} mapping '{buffer_field}' not found in SharedMemoryLayout. Exiting task.")
        return

    while True:
        try:
            # Low-latency polling via symbol_info_tick
            tick = mt5.symbol_info_tick(symbol)
            if tick is None:
                await asyncio.sleep(0.001)
                continue
            
            # Lag Shield duplicate check
            if tick.time_msc == prev_time_msc:
                # Duplicate tick, sleep 100 microseconds to limit CPU usage
                await asyncio.sleep(0.0001)
                continue
                
            prev_time_msc = tick.time_msc
            
            # Write tick parameters to the circular ring buffer in shared memory
            write_idx = getattr(layout, write_idx_field)
            tick_struct = buffer_array[write_idx]
            tick_struct.bid = tick.bid
            tick_struct.ask = tick.ask
            # Use volume_real if available and greater than zero; fallback to volume
            tick_struct.volume = tick.volume_real if tick.volume_real > 0 else float(tick.volume)
            tick_struct.time_msc = tick.time_msc
            
            # Lock-free update of writing indices and sequence counters
            setattr(layout, write_idx_field, (write_idx + 1) % 1000)
            setattr(layout, count_field, getattr(layout, count_field) + 1)
            
        except Exception as e:
            logger.error(f"Error in tick ingestion for {symbol}: {e}")
            await asyncio.sleep(0.1)
            
        # Yield control to allow concurrent tasks to run
        await asyncio.sleep(0)

async def main_loop(layout, shm):
    symbols = ["EURJPY", "USDJPY", "EURUSD"]
    tasks = [poll_symbol(symbol, layout) for symbol in symbols]
    try:
        await asyncio.gather(*tasks)
    except asyncio.CancelledError:
        logger.info("Ingestion tasks cancelled.")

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
        # First try to attach to existing segment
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
        asyncio.run(main_loop(layout, shm))
    except KeyboardInterrupt:
        logger.info("Ingestion worker shut down by keyboard interrupt.")
    finally:
        if shm:
            shm.close()
        mt5.shutdown()
        logger.info("MT5 connection closed.")
