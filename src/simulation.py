"""
simulation.py
Soil water balance simulation engine using multiple numerical integration schemes.
Handles continuous ODE solving for multi-day and multi-zone irrigation scenarios.
"""

import numpy as np


# ============================================================================
# CORE EVAPOTRANSPIRATION AND MOISTURE BALANCE FUNCTIONS
# ============================================================================

def calculate_daily_et(temp, wind, solar, humidity):
    """Computes a single daily evapotranspiration value from climate nodes."""
    et_val = 0.12 * temp + 0.35 * wind + 2.4 * solar - 0.025 * humidity
    if et_val < 0:
        return 0.0
    return et_val


def compute_next_moisture(s_current, rain, irrigation, et_loss, field_cap, kd=0.18):
    """Calculates the next day's soil water retention using mass balance."""
    if s_current > field_cap:
        drainage = kd * (s_current - field_cap)
    else:
        drainage = 0.0
        
    s_next = s_current + rain + irrigation - et_loss - drainage
    return max(0.0, s_next)


# ============================================================================
# SIMULATION CLASSES
# ============================================================================


class SoilWaterSimulator:
    """
    Main simulation engine for tracking soil water dynamics over time.
    Supports both Forward Euler and 4th-Order Runge-Kutta (RK4) integration.
    """
    
    def __init__(self, initial_moisture, field_capacity, wilting_point, alpha=0.08):
        """
        Initialize the simulator with soil parameters.
        
        Parameters:
        -----------
        initial_moisture : float
            Starting soil water storage (mm)
        field_capacity : float
            Maximum water the soil can retain (mm)
        wilting_point : float
            Minimum water threshold before crop stress (mm)
        alpha : float
            Drainage coefficient (default 0.08)
        """
        self.S0 = initial_moisture
        self.S_fc = field_capacity
        self.S_wp = wilting_point
        self.alpha = alpha
        self.kd = 0.18  # Drainage parameter
        
    def _moisture_derivative(self, S, ET, irrigation):
        """
        Computes dS/dt = -alpha*S - ET + I
        Represents the rate of soil water change.
        
        Parameters:
        -----------
        S : float
            Current soil moisture (mm)
        ET : float
            Evapotranspiration loss (mm/day)
        irrigation : float
            Applied irrigation depth (mm/day)
            
        Returns:
        --------
        float : Rate of moisture change
        """
        return -self.alpha * S - ET + irrigation
    
    def forward_euler_step(self, S_current, ET, irrigation, dt=1.0):
        """
        Single Forward Euler integration step: S_{n+1} = S_n + dt * f(S_n, ...)
        Simple but less accurate; accumulates truncation errors over time.
        
        Parameters:
        -----------
        S_current : float
            Current soil moisture
        ET : float
            Daily evapotranspiration
        irrigation : float
            Daily irrigation depth
        dt : float
            Time step size (default 1 day)
            
        Returns:
        --------
        float : Next day's moisture content
        """
        dS_dt = self._moisture_derivative(S_current, ET, irrigation)
        S_next = S_current + dt * dS_dt
        return max(0.0, S_next)
    
    def rk4_step(self, S_current, ET, irrigation, dt=1.0):
        """
        Single 4th-Order Runge-Kutta integration step.
        Averages four weighted slope estimates for improved accuracy and stability.
        
        Parameters:
        -----------
        S_current : float
            Current soil moisture
        ET : float
            Daily evapotranspiration (assumed constant over dt)
        irrigation : float
            Daily irrigation depth
        dt : float
            Time step (default 1 day)
            
        Returns:
        --------
        float : Next day's moisture content with RK4 accuracy
        """
        k1 = self._moisture_derivative(S_current, ET, irrigation)
        k2 = self._moisture_derivative(S_current + 0.5*dt*k1, ET, irrigation)
        k3 = self._moisture_derivative(S_current + 0.5*dt*k2, ET, irrigation)
        k4 = self._moisture_derivative(S_current + dt*k3, ET, irrigation)
        
        S_next = S_current + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        return max(0.0, S_next)
    
    def simulate_euler(self, weather_df, irrigation_schedule, days=30):
        """
        Run a complete simulation using Forward Euler method.
        
        Parameters:
        -----------
        weather_df : pandas.DataFrame
            Columns: ['temperature_c', 'wind_speed_mps', 'solar_index', 'humidity_pct']
        irrigation_schedule : array-like
            Daily irrigation depths (mm) for each day
        days : int
            Number of days to simulate
            
        Returns:
        --------
        dict : 'times', 'moisture', 'et_loss', 'stress_flags'
        """
        times = np.arange(days + 1)
        moisture_track = np.zeros(days + 1)
        et_track = np.zeros(days)
        stress_flags = np.zeros(days, dtype=bool)
        
        moisture_track[0] = self.S0
        
        for day in range(days):
            # Calculate daily ET from weather
            temp = weather_df.iloc[day]['temperature_c']
            wind = weather_df.iloc[day]['wind_speed_mps']
            solar = weather_df.iloc[day]['solar_index']
            humidity = weather_df.iloc[day]['humidity_pct']
            
            et_daily = calculate_daily_et(temp, wind, solar, humidity)
            et_track[day] = et_daily
            
            # Get irrigation for this day
            irrig = irrigation_schedule[day] if day < len(irrigation_schedule) else 0.0
            
            # Single Euler step
            moisture_track[day + 1] = self.forward_euler_step(
                moisture_track[day], et_daily, irrig
            )
            
            # Flag crop stress if below wilting point
            stress_flags[day] = moisture_track[day + 1] < self.S_wp
        
        return {
            'times': times,
            'moisture': moisture_track,
            'et_loss': et_track,
            'stress_flags': stress_flags,
            'method': 'Forward Euler'
        }
    
    def simulate_rk4(self, weather_df, irrigation_schedule, days=30):
        """
        Run a complete simulation using 4th-Order Runge-Kutta method.
        More accurate and stable than Euler; recommended for precision work.
        
        Parameters:
        -----------
        weather_df : pandas.DataFrame
            Columns: ['temperature_c', 'wind_speed_mps', 'solar_index', 'humidity_pct']
        irrigation_schedule : array-like
            Daily irrigation depths (mm) for each day
        days : int
            Number of days to simulate
            
        Returns:
        --------
        dict : 'times', 'moisture', 'et_loss', 'stress_flags'
        """
        times = np.arange(days + 1)
        moisture_track = np.zeros(days + 1)
        et_track = np.zeros(days)
        stress_flags = np.zeros(days, dtype=bool)
        
        moisture_track[0] = self.S0
        
        for day in range(days):
            temp = weather_df.iloc[day]['temperature_c']
            wind = weather_df.iloc[day]['wind_speed_mps']
            solar = weather_df.iloc[day]['solar_index']
            humidity = weather_df.iloc[day]['humidity_pct']
            
            et_daily = calculate_daily_et(temp, wind, solar, humidity)
            et_track[day] = et_daily
            
            irrig = irrigation_schedule[day] if day < len(irrigation_schedule) else 0.0
            
            # Single RK4 step
            moisture_track[day + 1] = self.rk4_step(
                moisture_track[day], et_daily, irrig
            )
            
            stress_flags[day] = moisture_track[day + 1] < self.S_wp
        
        return {
            'times': times,
            'moisture': moisture_track,
            'et_loss': et_track,
            'stress_flags': stress_flags,
            'method': '4th-Order Runge-Kutta'
        }
    
    def compare_methods(self, weather_df, irrigation_schedule, days=30):
        """
        Run both Euler and RK4 simulations and return side-by-side comparison.
        Useful for validating numerical stability and accuracy differences.
        
        Returns:
        --------
        tuple : (euler_result, rk4_result)
        """
        euler_result = self.simulate_euler(weather_df, irrigation_schedule, days)
        rk4_result = self.simulate_rk4(weather_df, irrigation_schedule, days)
        return euler_result, rk4_result


class MultiZoneSimulator:
    """
    Extension for simulating multiple farm zones with shared irrigation lines.
    Handles zone-specific soil parameters and aggregated water delivery constraints.
    """
    
    def __init__(self, zone_params):
        """
        Initialize multi-zone simulation.
        
        Parameters:
        -----------
        zone_params : dict
            Keys = zone_id, Values = dict with 'initial_moisture', 'field_capacity', 
            'wilting_point', etc.
        """
        self.zones = {}
        self.zone_ids = list(zone_params.keys())
        
        for zone_id, params in zone_params.items():
            self.zones[zone_id] = SoilWaterSimulator(
                params.get('initial_moisture', 25.0),
                params.get('field_capacity', 35.0),
                params.get('wilting_point', 16.6),
                params.get('alpha', 0.08)
            )
    
    def simulate_zones(self, weather_df, zone_irrigation_dict, days=30, method='rk4'):
        """
        Simulate all zones simultaneously.
        
        Parameters:
        -----------
        weather_df : pandas.DataFrame
            Common weather data for all zones
        zone_irrigation_dict : dict
            Keys = zone_id, Values = array of daily irrigation depths
        days : int
            Simulation length
        method : str
            'euler' or 'rk4'
            
        Returns:
        --------
        dict : Keys = zone_id, Values = simulation results
        """
        results = {}
        
        for zone_id in self.zone_ids:
            irrig_schedule = zone_irrigation_dict.get(zone_id, np.zeros(days))
            
            if method.lower() == 'rk4':
                results[zone_id] = self.zones[zone_id].simulate_rk4(
                    weather_df, irrig_schedule, days
                )
            else:
                results[zone_id] = self.zones[zone_id].simulate_euler(
                    weather_df, irrig_schedule, days
                )
        
        return results
    
    def get_zone_summary(self, results):
        """
        Extract key statistics from multi-zone simulation results.
        
        Returns:
        --------
        dict : Final moisture, stress days count, mean ET for each zone
        """
        summary = {}
        for zone_id, result in results.items():
            summary[zone_id] = {
                'final_moisture': result['moisture'][-1],
                'min_moisture': np.min(result['moisture']),
                'max_moisture': np.max(result['moisture']),
                'stress_days': np.sum(result['stress_flags']),
                'mean_et': np.mean(result['et_loss']),
                'total_et': np.sum(result['et_loss'])
            }
        return summary
