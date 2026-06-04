import os
import sys
import time
import logging
import multiprocessing

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] [Orchestrator] %(message)s")
logger = logging.getLogger("main_orchestrator")

# Add paths to sys.path to ensure core_ipc and sisyphus_prod are resolvable
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)
if current_dir not in sys.path:
    sys.path.append(current_dir)

from sisyphus_prod.core_ipc.shared_memory_space import initialize_shared_block

def run_async_io_gateway(shm_name):
    """
    Runner for Process A: Async I/O Gateway.
    Attempts to load and run ingestion and execution workers.
    Falls back to running a simulated gateway loop if real workers are missing.
    """
    import asyncio
    import logging
    
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] [Process A] %(message)s")
    proc_logger = logging.getLogger("ProcessA_Gateway")
    proc_logger.info("Initializing Process A: Async I/O Gateway...")
    
    # Try importing real ingestion and execution workers if they exist
    try:
        from sisyphus_prod.process_a_io.ingestion_worker import start_ingestion
        from sisyphus_prod.process_a_io.execution_worker import start_execution
        proc_logger.info("Real ingestion and execution workers found. Starting real gateway tasks...")
        
        async def main_gateway():
            await asyncio.gather(
                start_ingestion(shm_name),
                start_execution(shm_name)
            )
        asyncio.run(main_gateway())
    except ImportError:
        proc_logger.warning("Real ingestion/execution workers not found or failed to import. Starting mock Gateway loop.")
        
        from sisyphus_prod.core_ipc.shared_memory_space import get_shared_state
        shm, state = get_shared_state(shm_name)
        
        async def mock_gateway_loop():
            try:
                tick_count = 0
                while True:
                    tick_count += 1
                    # Read parameters from shared memory
                    regime = state.regime_mode
                    bias = state.bias_direction
                    lock = state.macro_lock
                    lot = state.target_lot_size
                    upper = state.upper_limit
                    lower = state.lower_limit
                    
                    if tick_count % 3 == 0:
                        proc_logger.info(
                            f"[Mock Ingestion] SHM Data: regime={regime}, bias={bias}, "
                            f"lock={lock}, lot={lot:.2f}, limits=({lower:.2f}, {upper:.2f})"
                        )
                    await asyncio.sleep(1.0)
            except asyncio.CancelledError:
                proc_logger.info("Mock gateway loop cancelled.")
            finally:
                shm.close()
                
        try:
            asyncio.run(mock_gateway_loop())
        except KeyboardInterrupt:
            proc_logger.info("Mock gateway stopped.")

def run_compute_engine(shm_name):
    """
    Runner for Process B: High-Performance Compute Engine.
    Starts the fundamental macroeconomic worker and attempts to run mathematical
    kernels/matrix buffers if available.
    """
    import asyncio
    import logging
    
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] [Process B] %(message)s")
    proc_logger = logging.getLogger("ProcessB_Compute")
    proc_logger.info("Initializing Process B: Compute Engine...")
    
    from sisyphus_prod.process_b_compute.fundamental_worker import FundamentalWorker
    
    async def main_compute():
        worker = FundamentalWorker(shm_name)
        tasks = [asyncio.create_task(worker.start())]
        
        # Try to import and run matrix buffer calculations if they exist
        try:
            from sisyphus_prod.process_b_compute.matrix_buffers import run_matrix_engine
            proc_logger.info("Real matrix buffers engine found. Starting matrix engine task...")
            tasks.append(asyncio.create_task(run_matrix_engine(shm_name)))
        except ImportError:
            proc_logger.warning("Real matrix_buffers engine not found. Running with Fundamental Worker only.")
            
        await asyncio.gather(*tasks)
        
    try:
        asyncio.run(main_compute())
    except KeyboardInterrupt:
        proc_logger.info("Compute engine stopped.")

def set_cpu_affinity(proc, core_id):
    """
    Sets CPU core affinity for a given process using psutil.
    Handles single-core environments and permission errors gracefully.
    """
    import psutil
    try:
        p = psutil.Process(proc.pid)
        num_cores = psutil.cpu_count()
        if num_cores:
            target_core = core_id % num_cores
            p.cpu_affinity([target_core])
            logger.info(f"Successfully bound Process PID {proc.pid} to CPU Core {target_core}.")
        else:
            logger.warning("Could not determine CPU core count. Affinity skipped.")
    except Exception as e:
        logger.warning(f"Could not bind Process PID {proc.pid} to CPU Core {core_id}: {e}")

if __name__ == "__main__":
    logger.info("Initializing Sisyphus Multi-Horizon Trading Engine...")
    
    # 1. Allocate block-aligned volatile memory segment
    shm_buffer = initialize_shared_block("sisyphus_shm")
    
    # 2. Instantiate isolated multi-processing workers
    proc_a = multiprocessing.Process(
        target=run_async_io_gateway,
        args=(shm_buffer.name,),
        name="ProcessA_Gateway"
    )
    proc_b = multiprocessing.Process(
        target=run_compute_engine,
        args=(shm_buffer.name,),
        name="ProcessB_Compute"
    )
    
    # 3. Fire parallel process threads
    logger.info("Spawning Process A and Process B...")
    proc_a.start()
    proc_b.start()
    
    # 4. Hardware Isolation: Bind Process A to Core 0, Process B to Core 1
    logger.info("Configuring CPU core affinity (Hardware Isolation)...")
    set_cpu_affinity(proc_a, 0)
    set_cpu_affinity(proc_b, 1)
    
    logger.info("Engine running successfully. Press Ctrl+C to terminate.")
    
    # 5. Monitor processes and handle graceful shutdown
    try:
        while proc_a.is_alive() and proc_b.is_alive():
            time.sleep(1.0)
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt received in orchestrator. Shutting down worker processes...")
    finally:
        # Graceful shutdown process
        logger.info("Terminating Process A...")
        proc_a.terminate()
        logger.info("Terminating Process B...")
        proc_b.terminate()
        
        proc_a.join(timeout=3)
        proc_b.join(timeout=3)
        
        if proc_a.is_alive():
            logger.warning("Process A did not terminate gracefully. Forcing kill...")
            proc_a.kill()
        if proc_b.is_alive():
            logger.warning("Process B did not terminate gracefully. Forcing kill...")
            proc_b.kill()
            
        # Clean up shared memory
        try:
            logger.info("Cleaning up shared memory segments...")
            shm_buffer.close()
            shm_buffer.unlink()
            logger.info("Shared memory cleaned up successfully.")
        except Exception as e:
            logger.error(f"Error cleaning up shared memory: {e}")
            
    logger.info("Sisyphus engine shutdown completed.")
