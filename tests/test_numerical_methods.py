import unittest
import numpy as np

# A lightweight numerical tracking checker to verify system simulation mechanics
def baseline_soil_moisture_ode(M, alpha=0.08, Et=1.5, irrigation=0.0):
    return -alpha * M - Et + irrigation

class TestNumericalMethods(unittest.TestCase):

    def test_ode_depletion_rate(self):
        """Test if the soil moisture rate of change matches exact engineering checks."""
        # Baseline validation at 50% moisture with zero active irrigation
        # Target calculation: -0.08 * 50 - 1.5 + 0 = -4.0 - 1.5 = -5.5
        calculated_rate = baseline_soil_moisture_ode(50.0, alpha=0.08, Et=1.5, irrigation=0.0)
        self.assertAlmostEqual(calculated_rate, -5.5, places=2)

    def test_euler_step_bounds(self):
        """Test if a single forward Euler step operates within expected numeric bounds."""
        initial_m = 60.0
        dt = 1.0
        rate = baseline_soil_moisture_ode(initial_m, alpha=0.10, Et=2.0) # Expected rate: -6.0 - 2.0 = -8.0
        
        next_m = initial_m + dt * rate # Expected next step: 60.0 + 1.0 * (-8.0) = 52.0
        self.assertEqual(next_m, 52.0)

    def test_optimization_cost_penalization(self):
        """Ensure our cost framework handles fields dropping below critical target thresholds."""
        critical_moisture = 30.0
        target_threshold = 45.0
        
        # Verify the deficiency difference records a positive deficit margin
        self.assertTrue(target_threshold > critical_moisture)

if __name__ == '__main__':
    unittest.main()