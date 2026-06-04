import os
import time
import math
import asyncio
import logging
import datetime
from dotenv import load_dotenv
import finnhub

# Import shared memory access
from sisyphus_prod.core_ipc.shared_memory_space import get_shared_state, initialize_shared_block

logger = logging.getLogger("fundamental_worker")

# Decay parameters:
# lambda = ln(2) / 30 for 30-minute half-life
DECAY_LAMBDA = math.log(2.0) / 30.0
# Decay window: 60 minutes
BIAS_WINDOW_MINUTES = 60.0
# Threshold above which bias direction becomes non-zero
BIAS_THRESHOLD = 0.05

def parse_value(val):
    """
    Parses a string representing an economic indicator value to a float.
    Handles multipliers like K, M, B, and percentage signs.
    """
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
        
    val_str = str(val).strip().upper()
    if not val_str or val_str in ['NONE', 'NULL']:
        return None
        
    # Remove common currency symbols and formatting commas
    for char in [',', '$', '¥', '€', '£']:
        val_str = val_str.replace(char, '')
        
    multiplier = 1.0
    if val_str.endswith('%'):
        val_str = val_str.rstrip('%')
    elif val_str.endswith('K'):
        multiplier = 1e3
        val_str = val_str.rstrip('K')
    elif val_str.endswith('M'):
        multiplier = 1e6
        val_str = val_str.rstrip('M')
    elif val_str.endswith('B'):
        multiplier = 1e9
        val_str = val_str.rstrip('B')
        
    try:
        return float(val_str) * multiplier
    except ValueError:
        logger.warning(f"Could not convert string value to float: {val}")
        return None

def calculate_surprise(actual_str, estimate_str):
    """
    Calculates the surprise value between actual and estimate.
    For percentage strings, uses the absolute difference.
    For standard numbers/counts, uses the percentage difference * 100.
    """
    is_pct = False
    if isinstance(actual_str, str) and '%' in actual_str:
        is_pct = True
    elif isinstance(estimate_str, str) and '%' in estimate_str:
        is_pct = True
        
    act = parse_value(actual_str)
    est = parse_value(estimate_str)
    
    if act is None or est is None:
        return 0.0
        
    if is_pct:
        # e.g., 0.5% vs 0.2% -> surprise is 0.3
        return act - est
    else:
        # e.g., 178K vs 175K -> surprise is percentage deviation ((178-175)/175)*100 = 1.714
        if est != 0.0:
            return ((act - est) / abs(est)) * 100.0
        else:
            return act - est

class SimulatedNewsScheduler:
    """
    Generates mock news events anchored relative to start time.
    Allows real-time verification of lock transitions, releases, and decays.
    """
    def __init__(self):
        self.start_time = time.time()
        logger.info(f"Simulation Scheduler active. Anchored at t_0 = {datetime.datetime.fromtimestamp(self.start_time).strftime('%Y-%m-%d %H:%M:%S')}")
        
    def get_events(self):
        now = time.time()
        events = []
        
        # 1. Past Event: Released 15 minutes before the script started.
        t_past = self.start_time - 15 * 60
        events.append({
            "event": "Simulated US CPI MoM",
            "country": "US",
            "impact": "high",
            "time": int(t_past),
            "actual": "0.5%",
            "estimate": "0.2%",
            "prev": "0.1%",
            "unit": "%"
        })
        
        # 2. Near Future Event: Scheduled to release 2 minutes after script start.
        t_near = self.start_time + 120
        is_released = now >= t_near
        events.append({
            "event": "Simulated JP Interest Rate Decision",
            "country": "JP",
            "impact": "high",
            "time": int(t_near),
            "actual": "0.50%" if is_released else None,
            "estimate": "0.25%",
            "prev": "0.10%",
            "unit": "%"
        })
        
        # 3. Future Event: Scheduled to release 15 minutes after script start.
        t_far = self.start_time + 900
        is_far_released = now >= t_far
        events.append({
            "event": "Simulated EU HICP YoY",
            "country": "EU",
            "impact": "high",
            "time": int(t_far),
            "actual": "2.5%" if is_far_released else None,
            "estimate": "2.1%",
            "prev": "2.0%",
            "unit": "%"
        })
        
        return events

class FundamentalWorker:
    def __init__(self, shm_name="sisyphus_shm"):
        self.shm_name = shm_name
        self.events_cache = []
        self.simulated_scheduler = None
        self.use_simulation = True
        
        load_dotenv()
        self.api_key = os.getenv("FINNHUB_API_KEY")
        
        # Check if the API key is set and is not the default placeholder
        if self.api_key and not self.api_key.startswith("YOUR_") and self.api_key.strip():
            try:
                self.finnhub_client = finnhub.Client(api_key=self.api_key)
                self.use_simulation = False
                logger.info("Finnhub economic calendar API client successfully initialized.")
            except Exception as e:
                logger.error(f"Failed to initialize Finnhub client: {e}. Falling back to simulation mode.")
                self.use_simulation = True
        else:
            logger.info("No valid FINNHUB_API_KEY detected. Initializing simulation mode fallback.")
            self.use_simulation = True
            
        if self.use_simulation:
            self.simulated_scheduler = SimulatedNewsScheduler()
            
    async def poll_calendar_loop(self):
        """
        Polls the news calendar once per hour.
        In simulation mode, this fetches simulated events.
        """
        while True:
            try:
                if self.use_simulation:
                    logger.debug("Retrieving events from simulated scheduler cache.")
                    self.events_cache = self.simulated_scheduler.get_events()
                else:
                    logger.info("Polling Finnhub API for macroeconomic schedule...")
                    now_utc = datetime.datetime.now(datetime.timezone.utc)
                    
                    # Fetch window: 2 hours ago to 22 hours in the future
                    from_date = (now_utc - datetime.timedelta(hours=2)).strftime('%Y-%m-%d')
                    to_date = (now_utc + datetime.timedelta(hours=22)).strftime('%Y-%m-%d')
                    
                    response = self.finnhub_client.calendar_economic(_from=from_date, to=to_date)
                    calendar_events = response.get('economicCalendar', [])
                    
                    temp_events = []
                    for ev in calendar_events:
                        country = ev.get('country', '').upper()
                        impact = ev.get('impact', '').lower()
                        
                        # Filter country='US,JP,EU', impact='high'
                        if country in ['US', 'JP', 'EU'] and impact == 'high':
                            ev_time = ev.get('time')
                            if isinstance(ev_time, str):
                                try:
                                    dt = datetime.datetime.strptime(ev_time, "%Y-%m-%d %H:%M:%S")
                                    dt = dt.replace(tzinfo=datetime.timezone.utc)
                                    ev['time'] = int(dt.timestamp())
                                except ValueError:
                                    logger.warning(f"Could not parse event date string '{ev_time}'")
                                    continue
                            elif isinstance(ev_time, (int, float)):
                                ev['time'] = int(ev_time)
                            else:
                                logger.warning(f"Invalid time format in event: {ev_time}")
                                continue
                            temp_events.append(ev)
                            
                    self.events_cache = temp_events
                    logger.info(f"Economic calendar updated. Cached {len(self.events_cache)} high-impact releases.")
            except Exception as e:
                logger.error(f"Error polling Finnhub calendar: {e}")
                if not self.events_cache:
                    logger.warning("Falling back to simulation events to avoid empty data state.")
                    if not self.simulated_scheduler:
                        self.simulated_scheduler = SimulatedNewsScheduler()
                    self.events_cache = self.simulated_scheduler.get_events()
                    
            await asyncio.sleep(3600)

    async def update_shared_memory_loop(self):
        """
        Runs every 5 seconds. Connects to shared memory and updates
        macro_lock and bias_direction based on cached events.
        """
        logger.info("Connecting to shared memory block in update loop...")
        shm, state = get_shared_state(self.shm_name)
        
        try:
            while True:
                if self.use_simulation and self.simulated_scheduler:
                    self.events_cache = self.simulated_scheduler.get_events()
                    
                current_time = time.time()
                total_bias = 0.0
                macro_lock_active = False
                
                for ev in self.events_cache:
                    event_time = ev.get('time')
                    if event_time is None:
                        continue
                        
                    time_to_event = event_time - current_time
                    
                    # 1. Macro Lock trigger: starts 15 minutes (900s) before release,
                    # remains locked until 5 minutes (300s) after release.
                    if -300 <= time_to_event <= 900:
                        macro_lock_active = True
                        
                    # 2. Bias Calculation and Decay:
                    # Apply surprise vector only if event has actually occurred
                    t_elapsed_min = (current_time - event_time) / 60.0
                    if 0.0 <= t_elapsed_min <= BIAS_WINDOW_MINUTES:
                        actual = ev.get('actual')
                        estimate = ev.get('estimate')
                        
                        if actual is not None and estimate is not None:
                            surprise = calculate_surprise(actual, estimate)
                            
                            # Inverted indicator adjustments (higher is negative for currency)
                            event_name = ev.get('event', '').lower()
                            for kw in ["unemployment", "jobless claims"]:
                                if kw in event_name:
                                    surprise = -surprise
                                    break
                                    
                            # Decay surprise bias: Active Bias = S_v * e^(-lambda * t)
                            bias_contrib = surprise * math.exp(-DECAY_LAMBDA * t_elapsed_min)
                            total_bias += bias_contrib
                            
                # Commit updates to shared memory layout
                state.macro_lock = macro_lock_active
                state.macro_volatility_lock = macro_lock_active
                
                if total_bias > BIAS_THRESHOLD:
                    state.bias_direction = 1
                elif total_bias < -BIAS_THRESHOLD:
                    state.bias_direction = -1
                else:
                    state.bias_direction = 0
                    
                # Log active macro-economic states
                if macro_lock_active or abs(total_bias) > BIAS_THRESHOLD:
                    logger.info(
                        f"[News Engine] Lock={macro_lock_active} | "
                        f"Bias={total_bias:.4f} | Direction={state.bias_direction}"
                    )
                    
                await asyncio.sleep(5)
                
        except asyncio.CancelledError:
            logger.info("Shared memory update loop cancelled.")
        except Exception as e:
            logger.error(f"Error in shared memory update loop: {e}")
        finally:
            shm.close()
            logger.info("Closed shared memory connection in update loop.")

    async def start(self):
        """Starts both background tasks concurrently."""
        await asyncio.gather(
            self.poll_calendar_loop(),
            self.update_shared_memory_loop()
        )

if __name__ == "__main__":
    # Setup logger details
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    logger.info("Starting standalone Fundamental Worker check...")
    
    # Initialize shared memory segment for standalone run
    shm = initialize_shared_block("sisyphus_shm")
    
    worker = FundamentalWorker("sisyphus_shm")
    try:
        asyncio.run(worker.start())
    except KeyboardInterrupt:
        logger.info("Fundamental Worker shut down by user.")
    finally:
        shm.close()
        try:
            shm.unlink()
        except Exception:
            pass
