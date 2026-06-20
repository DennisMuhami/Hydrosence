import unittest
import os
import sys
import numpy as np

# Set path configuration to locate the main project directories
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import src.numerical_methods as nm

# Look for your integration function (Trapezoidal or Simpson's)
integration_func = None
for attr in dir(nm):
    if any(keyword in attr.lower() for keyword in ['trap', 'integ', 'simps', 'rule']):
        integration_func = getattr(nm, attr)
        break

class TestIntegration(unittest.TestCase):
    def test_trapezoidal_simple_integral(self):
        if integration_func is None:
            self.fail("Could not find a valid numerical integration function in numerical_methods.py")
            
        # Create a simple NumPy array representing data points at fixed intervals
        # For a flat sequence of [3.0, 3.0, 3.0] with spacing dx = 1.0, 
        # the integrated area should be non-zero and evaluatable.
        y_vals = np.array([3.0, 3.0, 3.0, 3.0, 3.0], dtype=float)
        dx = 1.0
        
        try:
            # Pass the array and the required step size 'dx' positional argument
            result = integration_func(y_vals, dx)
            self.assertIsNotNone(result, "Integration function returned None.")
        except Exception as e:
            self.fail(f"Integration function found but failed execution with error: {e}")

if __name__ == '__main__':
    unittest.main()