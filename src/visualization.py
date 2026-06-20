"""
visualization.py
Plotting and dashboard creation for telemetry data, simulations, and analysis.
Includes single plots, multi-panel dashboards, comparative visualizations, and statistical charts.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle


class TelemetryPlotter:
    """
    Generate basic plots for field telemetry data exploration.
    """
    
    @staticmethod
    def plot_single_variable(data_series, title, ylabel, xlabel="Time Index", 
                             color='steelblue', figsize=(10, 5)):
        """
        Create a simple line plot for a single telemetry variable.
        
        Parameters:
        -----------
        data_series : array-like
            Data values to plot
        title : str
            Plot title
        ylabel : str
            Y-axis label
        xlabel : str
            X-axis label
        color : str
            Line color
        figsize : tuple
            Figure dimensions
        """
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(data_series, marker='o', color=color, linestyle='-', linewidth=2, 
                markersize=4, alpha=0.8)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(True, linestyle=':', alpha=0.6)
        plt.tight_layout()
        return fig, ax
    
    @staticmethod
    def plot_bar_chart(data, labels, title, ylabel, figsize=(10, 5)):
        """
        Create a bar chart for categorical comparison.
        
        Parameters:
        -----------
        data : array-like
            Heights of bars
        labels : array-like
            Bar labels
        title : str
            Chart title
        ylabel : str
            Y-axis label
        figsize : tuple
            Figure dimensions
        """
        fig, ax = plt.subplots(figsize=figsize)
        colors = plt.cm.viridis(np.linspace(0, 1, len(data)))
        ax.bar(range(len(data)), data, color=colors, edgecolor='grey', alpha=0.8)
        ax.set_xticks(range(len(data)))
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(True, axis='y', linestyle=':', alpha=0.6)
        plt.tight_layout()
        return fig, ax
    
    @staticmethod
    def plot_scatter(x_data, y_data, title, xlabel, ylabel, figsize=(8, 6)):
        """
        Create a scatter plot to reveal correlations.
        
        Parameters:
        -----------
        x_data : array-like
            X-axis values
        y_data : array-like
            Y-axis values
        title : str
            Plot title
        xlabel : str
            X-axis label
        ylabel : str
            Y-axis label
        figsize : tuple
            Figure dimensions
        """
        fig, ax = plt.subplots(figsize=figsize)
        ax.scatter(x_data, y_data, color='coral', s=60, alpha=0.7, edgecolors='black', linewidth=0.5)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(True, linestyle=':', alpha=0.6)
        plt.tight_layout()
        return fig, ax


class SimulationVisualizer:
    """
    Advanced visualization for simulation results and comparative analysis.
    """
    
    @staticmethod
    def plot_moisture_trajectory(simulation_result, title="Soil Moisture Trajectory", figsize=(10, 6)):
        """
        Plot a single simulation's moisture profile over time.
        
        Parameters:
        -----------
        simulation_result : dict
            Result dict from SoilWaterSimulator.simulate_*()
        title : str
            Plot title
        figsize : tuple
            Figure dimensions
        """
        fig, ax = plt.subplots(figsize=figsize)
        times = simulation_result['times']
        moisture = simulation_result['moisture']
        
        ax.plot(times, moisture, marker='o', color='darkgreen', linewidth=2.5, 
                markersize=5, label='Soil Moisture')
        ax.fill_between(times, 0, moisture, alpha=0.3, color='green')
        
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel("Days", fontsize=10)
        ax.set_ylabel("Soil Water Storage (mm)", fontsize=10)
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.legend(loc='best')
        plt.tight_layout()
        return fig, ax
    
    @staticmethod
    def plot_comparative_methods(euler_result, rk4_result, wilting_point=None, figsize=(12, 6)):
        """
        Side-by-side comparison of Euler vs RK4 integration methods.
        Highlights the accuracy advantage of RK4.
        
        Parameters:
        -----------
        euler_result : dict
            Euler simulation result
        rk4_result : dict
            RK4 simulation result
        wilting_point : float, optional
            Critical crop stress threshold
        figsize : tuple
            Figure dimensions
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Plot 1: Direct Comparison
        ax1.plot(euler_result['times'], euler_result['moisture'], 
                marker='s', color='red', linestyle='--', linewidth=2, 
                markersize=4, label='Forward Euler', alpha=0.8)
        ax1.plot(rk4_result['times'], rk4_result['moisture'], 
                marker='o', color='blue', linestyle='-', linewidth=2.5, 
                markersize=5, label='4th-Order RK4', alpha=0.8)
        
        if wilting_point is not None:
            ax1.axhline(y=wilting_point, color='orange', linestyle=':', linewidth=2, 
                        label=f'Wilting Point ({wilting_point} mm)')
            ax1.fill_between(euler_result['times'], 0, wilting_point, 
                            alpha=0.1, color='red')
        
        ax1.set_title("Comparative Solver Trajectories", fontsize=12, fontweight='bold')
        ax1.set_xlabel("Days", fontsize=10)
        ax1.set_ylabel("Soil Moisture (mm)", fontsize=10)
        ax1.grid(True, linestyle=':', alpha=0.6)
        ax1.legend(loc='best')
        
        # Plot 2: Error/Difference
        difference = euler_result['moisture'] - rk4_result['moisture']
        ax2.plot(euler_result['times'], difference, marker='D', color='purple', 
                linewidth=2, markersize=5, label='Euler - RK4 Error')
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        ax2.fill_between(euler_result['times'], 0, difference, alpha=0.3, color='purple')
        
        ax2.set_title("Truncation Error Accumulation", fontsize=12, fontweight='bold')
        ax2.set_xlabel("Days", fontsize=10)
        ax2.set_ylabel("Moisture Difference (mm)", fontsize=10)
        ax2.grid(True, linestyle=':', alpha=0.6)
        ax2.legend(loc='best')
        
        plt.tight_layout()
        return fig, (ax1, ax2)
    
    @staticmethod
    def plot_multi_zone_dashboard(zone_results, zone_ids=None, figsize=(14, 8)):
        """
        Create a dashboard grid comparing all farm zones.
        
        Parameters:
        -----------
        zone_results : dict
            Keys = zone_id, Values = simulation result dicts
        zone_ids : list, optional
            Ordered list of zone IDs to plot (default: all keys)
        figsize : tuple
            Figure dimensions
        """
        if zone_ids is None:
            zone_ids = list(zone_results.keys())
        
        n_zones = len(zone_ids)
        fig = plt.figure(figsize=figsize)
        gs = gridspec.GridSpec(2, (n_zones + 1) // 2, figure=fig, hspace=0.3, wspace=0.3)
        
        for idx, zone_id in enumerate(zone_ids):
            ax = fig.add_subplot(gs[idx // 2, idx % ((n_zones + 1) // 2)])
            
            result = zone_results[zone_id]
            times = result['times']
            moisture = result['moisture']
            
            ax.plot(times, moisture, marker='o', color='darkgreen', linewidth=2, 
                   markersize=4, alpha=0.8)
            ax.fill_between(times, 0, moisture, alpha=0.2, color='green')
            ax.set_title(f"Zone {zone_id}", fontsize=11, fontweight='bold')
            ax.set_xlabel("Days", fontsize=9)
            ax.set_ylabel("Moisture (mm)", fontsize=9)
            ax.grid(True, linestyle=':', alpha=0.5)
        
        fig.suptitle("Multi-Zone Soil Moisture Dashboard", fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout()
        return fig


class OptimizationVisualizer:
    """
    Plots for optimization results and cost analysis.
    """
    
    @staticmethod
    def plot_search_history(search_history, title="Optimization Search History", 
                           figsize=(10, 6)):
        """
        Visualize the objective function landscape explored during optimization.
        
        Parameters:
        -----------
        search_history : list of tuples
            [(depth1, obj1), (depth2, obj2), ...]
        title : str
            Plot title
        figsize : tuple
            Figure dimensions
        """
        depths = [h[0] for h in search_history]
        objectives = [h[1] for h in search_history]
        
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(depths, objectives, marker='o', color='navy', linewidth=2, 
               markersize=6, label='Objective Values')
        
        # Highlight minimum
        min_idx = np.argmin(objectives)
        ax.scatter([depths[min_idx]], [objectives[min_idx]], color='red', 
                  s=200, marker='*', zorder=5, label=f'Optimum ({depths[min_idx]:.4f} mm)')
        
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel("Daily Irrigation Depth (mm)", fontsize=10)
        ax.set_ylabel("Objective Function Value", fontsize=10)
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.legend(loc='best')
        plt.tight_layout()
        return fig, ax
    
    @staticmethod
    def plot_cost_vs_constraint(depths, costs, violations, figsize=(10, 6)):
        """
        Show trade-off between cost minimization and constraint satisfaction.
        
        Parameters:
        -----------
        depths : array-like
            Irrigation depths
        costs : array-like
            Direct operational costs
        violations : array-like
            Constraint violation penalties
        figsize : tuple
            Figure dimensions
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        ax.plot(depths, costs, marker='o', color='blue', linewidth=2, label='Direct Cost', alpha=0.8)
        ax.plot(depths, violations, marker='s', color='red', linewidth=2, label='Constraint Penalty', alpha=0.8)
        
        total = np.array(costs) + np.array(violations)
        ax.plot(depths, total, marker='^', color='purple', linewidth=2.5, 
               label='Total Objective', linestyle='--', alpha=0.9)
        
        ax.set_title("Cost vs. Constraint Trade-off Analysis", fontsize=12, fontweight='bold')
        ax.set_xlabel("Daily Irrigation Depth (mm)", fontsize=10)
        ax.set_ylabel("Cost / Penalty Value", fontsize=10)
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.legend(loc='best')
        plt.tight_layout()
        return fig, ax


class RiskVisualizer:
    """
    Monte Carlo and risk analysis visualizations.
    """
    
    @staticmethod
    def plot_monte_carlo_ensemble(samples, title, xlabel, figsize=(10, 6), n_bins=30):
        """
        Histogram of Monte Carlo sample distribution.
        
        Parameters:
        -----------
        samples : array-like
            MC sample values
        title : str
            Plot title
        xlabel : str
            X-axis label
        figsize : tuple
            Figure dimensions
        n_bins : int
            Histogram bins
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        ax.hist(samples, bins=n_bins, color='skyblue', edgecolor='black', alpha=0.8)
        
        # Add mean and std lines
        mean_val = np.mean(samples)
        std_val = np.std(samples)
        ax.axvline(mean_val, color='red', linestyle='-', linewidth=2, label=f'Mean: {mean_val:.2f}')
        ax.axvline(mean_val - std_val, color='orange', linestyle='--', linewidth=1.5, label=f'±1 Std Dev')
        ax.axvline(mean_val + std_val, color='orange', linestyle='--', linewidth=1.5)
        
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("Frequency (Count)", fontsize=10)
        ax.grid(True, axis='y', linestyle=':', alpha=0.6)
        ax.legend(loc='best')
        plt.tight_layout()
        return fig, ax
    
    @staticmethod
    def plot_stress_risk_heatmap(monte_carlo_result, daily_irrigation, figsize=(12, 5)):
        """
        Visualize stress event frequency and risk distribution.
        
        Parameters:
        -----------
        monte_carlo_result : dict
            Result from MonteCarloRiskAnalyzer.run_monte_carlo()
        daily_irrigation : float
            Irrigation depth used in MC
        figsize : tuple
            Figure dimensions
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Histogram of stress events
        stress_histogram = monte_carlo_result['stress_events_histogram']
        ax1.hist(stress_histogram, bins=20, color='tomato', edgecolor='black', alpha=0.8)
        ax1.axvline(np.mean(stress_histogram), color='blue', linestyle='--', linewidth=2, 
                   label=f'Mean: {np.mean(stress_histogram):.2f} days')
        ax1.set_title(f"Stress Event Distribution (Irrigation: {daily_irrigation} mm/day)", 
                     fontsize=11, fontweight='bold')
        ax1.set_xlabel("Number of Stress Days", fontsize=10)
        ax1.set_ylabel("Simulation Runs", fontsize=10)
        ax1.legend()
        ax1.grid(True, axis='y', linestyle=':', alpha=0.6)
        
        # Risk summary box
        ax2.axis('off')
        stress_prob = monte_carlo_result['stress_probability']
        mean_stress = monte_carlo_result['mean_stress_days']
        n_runs = len(stress_histogram)
        
        summary_text = (
            f"MONTE CARLO RISK SUMMARY\n"
            f"{'='*35}\n"
            f"Number of simulations: {n_runs}\n"
            f"Daily irrigation: {daily_irrigation:.4f} mm\n"
            f"\n"
            f"Stress probability: {stress_prob*100:.2f}%\n"
            f"Mean stress days/run: {mean_stress:.2f}\n"
            f"\n"
            f"Final moisture (mean): {monte_carlo_result['final_moisture_mean']:.2f} mm\n"
            f"Final moisture (std): {monte_carlo_result['final_moisture_std']:.2f} mm\n"
            f"\n"
            f"Min moisture (mean): {monte_carlo_result['min_moisture_mean']:.2f} mm\n"
            f"Min moisture (std): {monte_carlo_result['min_moisture_std']:.2f} mm"
        )
        
        ax2.text(0.1, 0.5, summary_text, fontsize=10, family='monospace',
                verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        return fig, (ax1, ax2)


class StatisticsVisualizer:
    """
    Summary statistics and table visualizations.
    """
    
    @staticmethod
    def print_simulation_summary(result, wilting_point=None, field_capacity=None):
        """
        Print formatted summary statistics from a simulation result.
        
        Parameters:
        -----------
        result : dict
            Simulation result from SoilWaterSimulator
        wilting_point : float, optional
            Crop safety threshold
        field_capacity : float, optional
            Maximum retention capacity
        """
        moisture = result['moisture']
        et_loss = result['et_loss']
        stress_days = np.sum(result['stress_flags'])
        
        print("\n" + "="*50)
        print("SIMULATION SUMMARY")
        print("="*50)
        print(f"Method: {result['method']}")
        print(f"Simulation days: {len(result['times']) - 1}")
        print()
        print("SOIL MOISTURE STATISTICS (mm):")
        print(f"  Initial: {moisture[0]:.2f}")
        print(f"  Final: {moisture[-1]:.2f}")
        print(f"  Mean: {np.mean(moisture):.2f}")
        print(f"  Min: {np.min(moisture):.2f}")
        print(f"  Max: {np.max(moisture):.2f}")
        
        if wilting_point is not None:
            print(f"  Wilting point: {wilting_point:.2f}")
            print(f"  Below wilting: {stress_days} days")
        
        if field_capacity is not None:
            print(f"  Field capacity: {field_capacity:.2f}")
        
        print()
        print("EVAPOTRANSPIRATION (mm/day):")
        print(f"  Mean daily ET: {np.mean(et_loss):.2f}")
        print(f"  Total ET: {np.sum(et_loss):.2f}")
        print(f"  Min ET: {np.min(et_loss):.2f}")
        print(f"  Max ET: {np.max(et_loss):.2f}")
        print("="*50 + "\n")
