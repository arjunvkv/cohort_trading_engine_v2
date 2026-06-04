import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from sisyphus_prod.core_ipc.shared_memory_space import SharedMemoryLayout, get_shared_memory, get_layout_from_buffer
    print("SUCCESS: Imported shared_memory_space")
except Exception as e:
    print(f"FAILED: Import shared_memory_space: {e}")

try:
    import sisyphus_prod.process_a_io.ingestion_worker as iw
    print("SUCCESS: Imported ingestion_worker")
except Exception as e:
    print(f"FAILED: Import ingestion_worker: {e}")

try:
    import sisyphus_prod.process_a_io.execution_worker as ew
    print("SUCCESS: Imported execution_worker")
except Exception as e:
    print(f"FAILED: Import execution_worker: {e}")
