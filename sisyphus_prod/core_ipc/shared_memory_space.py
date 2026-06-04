import ctypes
from multiprocessing import shared_memory

class TickStruct(ctypes.Structure):
    _fields_ = [
        ("bid", ctypes.c_double),
        ("ask", ctypes.c_double),
        ("volume", ctypes.c_double),
        ("time_msc", ctypes.c_int64),
    ]

class SymbolState(ctypes.Structure):
    _fields_ = [
        ("regime_mode", ctypes.c_uint8),          # 0 = Sideways, 1 = Trending
        ("bias_direction", ctypes.c_int8),        # -1 = Short, 0 = Neutral, 1 = Long
        ("macro_lock", ctypes.c_bool),            # True = Safety lock on news
        ("macro_volatility_lock", ctypes.c_bool), # Alias for news lock
        ("upper_limit", ctypes.c_double),         # Upper limit for sideways
        ("lower_limit", ctypes.c_double),         # Lower limit for sideways
        ("target_lot_size", ctypes.c_double),     # Scaled lot size from Process B
        ("atr_hourly", ctypes.c_double),          # ATR Hourly in pips/points
    ]

class SharedMemoryLayout(ctypes.Structure):
    _fields_ = [
        # Symbol States
        ("eurjpy", SymbolState),
        ("usdjpy", SymbolState),
        ("eurusd", SymbolState),
        
        # EURJPY tick ring buffer
        ("eurjpy_buffer", TickStruct * 1000),
        ("eurjpy_write_idx", ctypes.c_uint32),
        ("eurjpy_count", ctypes.c_uint64),
        
        # USDJPY tick ring buffer
        ("usdjpy_buffer", TickStruct * 1000),
        ("usdjpy_write_idx", ctypes.c_uint32),
        ("usdjpy_count", ctypes.c_uint64),
        
        # EURUSD tick ring buffer
        ("eurusd_buffer", TickStruct * 1000),
        ("eurusd_write_idx", ctypes.c_uint32),
        ("eurusd_count", ctypes.c_uint64),
    ]

SHM_NAME = "sisyphus_shm"

def get_shared_memory(create=False):
    """
    Allocates or connects to the shared memory segment.
    """
    size = ctypes.sizeof(SharedMemoryLayout)
    if create:
        # Try to clean up existing one first if creating to avoid size mismatch or state leaks
        try:
            temp_shm = shared_memory.SharedMemory(name=SHM_NAME)
            temp_shm.close()
            temp_shm.unlink()
        except Exception:
            pass
        shm = shared_memory.SharedMemory(name=SHM_NAME, create=True, size=size)
    else:
        shm = shared_memory.SharedMemory(name=SHM_NAME, create=False)
    return shm

def get_layout_from_buffer(buf):
    """
    Maps the SharedMemory buffer directly to the ctypes SharedMemoryLayout structure.
    """
    return SharedMemoryLayout.from_buffer(buf)
