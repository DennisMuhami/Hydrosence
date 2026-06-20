"""
optimization.py
Cost minimization and risk assessment for irrigation scheduling.
Includes iterative optimization search, Monte Carlo stochastic analysis,
and parameter tuning routines.
"""

import numpy as np
from simulation import SoilWaterSimulator


class IrrigationOptimizer:
    """
    Finds the cost-optimal daily irrigation depth that minimizes operational expenses
    while maintaining crop safety constraints.
    """
    
    def __init__(self, simulator, cost_per_unit=2.15):
        """
        Initialize the optimization engine.
        
        Parameters:
        -----------
        simulator : SoilWaterSimulator
            Pre-configured soil simulator instance
        cost_per_unit : float
            Cost per unit volume of irrigation ($/L/m²)
        """
        self.simulator = simulator
        self.cost_per_unit = cost_per_unit
        self.S_wp = simulator.S_wp  # Wilting point (safety constraint)
    
    def cost_function(self, daily_irrigation_depth, weather_df, days=30):
        """
        Computes total operational cost for a given fixed daily irrigation depth.
        Cost = daily_depth * days * cost_per_unit
        
        Parameters:
        -----------
        daily_irrigation_depth : float
            Constant irrigation depth applied every day (mm/day)
        weather_df : pandas.DataFrame
            Weather data for ET calculation
        days : int
            Simulation horizon
            
        Returns:
        --------
        float : Total operational cost
        """
        return daily_irrigation_depth * days * self.cost_per_unit
    
    def constraint_violation(self, daily_irrigation_depth, weather_df, days=30, penalty=1000.0):
        """
        Checks if the irrigation schedule violates crop safety constraints.
        Returns a penalty if soil moisture falls below wilting point.
        
        Parameters:
        -----------
        daily_irrigation_depth : float
            Irrigation depth to evaluate
        weather_df : pandas.DataFrame
            Weather conditions
        days : int
            Simulation length
        penalty : float
            Large penalty cost if constraint is violated
            
        Returns:
        --------
        float : Penalty cost (0 if constraint satisfied, penalty otherwise)
        """
        irrig_schedule = np.full(days, daily_irrigation_depth)
        result = self.simulator.simulate_rk4(weather_df, irrig_schedule, days)
        
        # Check if any moisture reading falls below wilting point
        if np.any(result['moisture'] < self.S_wp):
            violation_count = np.sum(result['stress_flags'])
            return violation_count * penalty
        
        return 0.0
    
    def objective_function(self, daily_irrigation_depth, weather_df, days=30, penalty_weight=1.0):
        """
        Combined objective: minimize cost while respecting safety constraints.
        obj = cost + penalty_weight * constraint_violation
        
        Parameters:
        -----------
        daily_irrigation_depth : float
            Candidate irrigation depth
        weather_df : pandas.DataFrame
            Weather data
        days : int
            Simulation period
        penalty_weight : float
            Weight on constraint violations
            
        Returns:
        --------
        float : Combined objective value (lower is better)
        """
        cost = self.cost_function(daily_irrigation_depth, weather_df, days)
        constraint_cost = self.constraint_violation(daily_irrigation_depth, weather_df, days)
        
        return cost + penalty_weight * constraint_cost
    
    def exhaustive_search(self, weather_df, depth_range=(0.0, 10.0), 
                         step=0.1, days=30, verbose=True):
        """
        Grid-based exhaustive search over irrigation depth space.
        Evaluates objective function at regular intervals.
        
        Parameters:
        -----------
        weather_df : pandas.DataFrame
            Weather conditions
        depth_range : tuple
            (min_depth, max_depth) in mm
        step : float
            Search grid resolution
        days : int
            Simulation horizon
        verbose : bool
            Print progress updates
            
        Returns:
        --------
        dict : 'optimal_depth', 'optimal_cost', 'history'
        """
        search_depths = np.arange(depth_range[0], depth_range[1] + step, step)
        objectives = []
        
        if verbose:
            print(f"\n--- EXHAUSTIVE SEARCH OPTIMIZATION ---")
            print(f"Search space: {depth_range[0]:.2f} to {depth_range[1]:.2f} mm")
            print(f"Grid resolution: {step:.3f} mm")
        
        for depth in search_depths:
            obj_val = self.objective_function(depth, weather_df, days)
            objectives.append(obj_val)
            
            if verbose and int(depth * 100) % 10 == 0:
                print(f"  Depth={depth:.2f} mm  →  Obj={obj_val:.4f}")
        
        optimal_idx = np.argmin(objectives)
        optimal_depth = search_depths[optimal_idx]
        optimal_cost = objectives[optimal_idx]
        
        if verbose:
            print(f"\n✓ OPTIMUM FOUND:")
            print(f"  Optimal irrigation depth: {optimal_depth:.4f} mm/day")
            print(f"  Objective value: {optimal_cost:.4f}")
        
        return {
            'optimal_depth': optimal_depth,
            'optimal_cost': optimal_cost,
            'history': list(zip(search_depths, objectives))
        }
    
    def gradient_free_search(self, weather_df, initial_depth=4.0, 
                            step_size=0.5, max_iterations=20, days=30, verbose=True):
        """
        Adaptive step-size optimization using gradient-free hill-climbing.
        Uses directional search to iteratively improve the solution.
        
        Parameters:
        -----------
        weather_df : pandas.DataFrame
            Weather data
        initial_depth : float
            Starting point for search
        step_size : float
            Initial step magnitude
        max_iterations : int
            Maximum iterations
        days : int
            Simulation length
        verbose : bool
            Print progress
            
        Returns:
        --------
        dict : 'optimal_depth', 'optimal_cost', 'iteration_history'
        """
        current_depth = initial_depth
        current_obj = self.objective_function(current_depth, weather_df, days)
        
        iteration_history = [(current_depth, current_obj)]
        step = step_size
        
        if verbose:
            print(f"\n--- GRADIENT-FREE OPTIMIZATION ---")
            print(f"Initial depth: {current_depth:.4f} mm")
            print(f"Initial objective: {current_obj:.4f}")
        
        for iteration in range(max_iterations):
            # Try step in positive direction
            candidate_plus = current_depth + step
            obj_plus = self.objective_function(candidate_plus, weather_df, days)
            
            # Try step in negative direction
            candidate_minus = current_depth - step
            obj_minus = self.objective_function(candidate_minus, weather_df, days)
            
            # Determine best direction
            if obj_plus < current_obj and obj_plus <= obj_minus:
                current_depth = candidate_plus
                current_obj = obj_plus
                if verbose:
                    print(f"  Iter {iteration+1}: depth={current_depth:.4f}, obj={current_obj:.4f} [+]")
            elif obj_minus < current_obj and obj_minus < obj_plus:
                current_depth = candidate_minus
                current_obj = obj_minus
                if verbose:
                    print(f"  Iter {iteration+1}: depth={current_depth:.4f}, obj={current_obj:.4f} [-]")
            else:
                # Reduce step size if no improvement
                step *= 0.5
                if verbose:
                    print(f"  Iter {iteration+1}: step reduced to {step:.4f}")
            
            iteration_history.append((current_depth, current_obj))
            
            # Convergence check
            if step < 1e-4:
                if verbose:
                    print("  → Converged (step size below threshold)")
                break
        
        if verbose:
            print(f"\n✓ OPTIMUM FOUND:")
            print(f"  Optimal irrigation depth: {current_depth:.4f} mm/day")
            print(f"  Objective value: {current_obj:.4f}")
        
        return {
            'optimal_depth': current_depth,
            'optimal_cost': current_obj,
            'iteration_history': iteration_history
        }


class MonteCarloRiskAnalyzer:
    """
    Stochastic risk quantification using Monte Carlo simulation.
    Evaluates crop failure probability under weather uncertainty.
    """
    
    def __init__(self, simulator, n_simulations=1000):
        """
        Initialize Monte Carlo analyzer.
        
        Parameters:
        -----------
        simulator : SoilWaterSimulator
            Base soil water simulator
        n_simulations : int
            Number of Monte Carlo runs
        """
        self.simulator = simulator
        self.n_simulations = n_simulations
    
    def run_monte_carlo(self, weather_df_mean, weather_uncertainty, 
                       daily_irrigation, days=30, verbose=True):
        """
        Run Monte Carlo ensemble by perturbing weather inputs.
        
        Parameters:
        -----------
        weather_df_mean : pandas.DataFrame
            Mean weather conditions
        weather_uncertainty : dict
            Std dev for each column: {'temperature_c': 2.5, 'wind_speed_mps': 0.5, ...}
        daily_irrigation : float or array
            Irrigation schedule (constant or time-varying)
        days : int
            Simulation period
        verbose : bool
            Print progress
            
        Returns:
        --------
        dict : Statistics on stress events, final moisture, etc.
        """
        stress_events = []
        final_moisture_samples = []
        min_moisture_samples = []
        
        if verbose:
            print(f"\n--- MONTE CARLO RISK ANALYSIS ({self.n_simulations} runs) ---")
        
        for run_idx in range(self.n_simulations):
            # Create perturbed weather for this run
            weather_perturbed = weather_df_mean.copy()
            
            for col, std_dev in weather_uncertainty.items():
                if col in weather_perturbed.columns:
                    noise = np.random.normal(0, std_dev, len(weather_perturbed))
                    weather_perturbed[col] = weather_perturbed[col] + noise
                    # Ensure physically reasonable bounds
                    if col == 'temperature_c':
                        weather_perturbed[col] = np.clip(weather_perturbed[col], -5, 50)
                    elif col == 'humidity_pct':
                        weather_perturbed[col] = np.clip(weather_perturbed[col], 10, 100)
                    elif col == 'wind_speed_mps':
                        weather_perturbed[col] = np.clip(weather_perturbed[col], 0, 20)
            
            # Run simulation with perturbed weather
            if np.isscalar(daily_irrigation):
                irrig_schedule = np.full(days, daily_irrigation)
            else:
                irrig_schedule = daily_irrigation
            
            result = self.simulator.simulate_rk4(weather_perturbed, irrig_schedule, days)
            
            # Collect statistics
            stress_count = np.sum(result['stress_flags'])
            stress_events.append(stress_count)
            final_moisture_samples.append(result['moisture'][-1])
            min_moisture_samples.append(np.min(result['moisture']))
            
            if verbose and (run_idx + 1) % 250 == 0:
                print(f"  Completed {run_idx + 1} / {self.n_simulations} runs")
        
        stress_events = np.array(stress_events)
        final_moisture_samples = np.array(final_moisture_samples)
        min_moisture_samples = np.array(min_moisture_samples)
        
        # Calculate risk statistics
        stress_probability = np.mean(stress_events > 0)
        mean_stress_days = np.mean(stress_events)
        
        if verbose:
            print(f"\n✓ MONTE CARLO RESULTS:")
            print(f"  Crop stress probability: {stress_probability*100:.2f}%")
            print(f"  Mean stress days per run: {mean_stress_days:.2f}")
            print(f"  Mean final moisture: {np.mean(final_moisture_samples):.2f} mm")
            print(f"  Mean minimum moisture: {np.mean(min_moisture_samples):.2f} mm")
        
        return {
            'stress_probability': stress_probability,
            'mean_stress_days': mean_stress_days,
            'stress_events_histogram': stress_events,
            'final_moisture_samples': final_moisture_samples,
            'min_moisture_samples': min_moisture_samples,
            'final_moisture_mean': np.mean(final_moisture_samples),
            'final_moisture_std': np.std(final_moisture_samples),
            'min_moisture_mean': np.mean(min_moisture_samples),
            'min_moisture_std': np.std(min_moisture_samples),
        }
    
    def confidence_interval(self, samples, confidence=0.95):
        """
        Compute confidence interval for a sample distribution.
        
        Parameters:
        -----------
        samples : array-like
            Sample values
        confidence : float
            Confidence level (0.95 for 95%)
            
        Returns:
        --------
        tuple : (mean, lower_bound, upper_bound)
        """
        mean_val = np.mean(samples)
        std_err = np.std(samples) / np.sqrt(len(samples))
        z_score = 1.96 if confidence == 0.95 else 2.576  # 95% and 99%
        margin = z_score * std_err
        
        return mean_val, mean_val - margin, mean_val + margin
