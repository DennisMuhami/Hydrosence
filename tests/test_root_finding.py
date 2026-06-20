import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import src.numerical_methods as nm

bisection_func = None
for attr in dir(nm):
    if 'bisect' in attr.lower():
        bisection_func = getattr(nm, attr)
        break

class TestRootFinding(unittest.TestCase):
    def test_bisection_clear_root(self):
        if bisection_func is None:
            self.fail("Could not find a bisection or root-finding function in numerical_methods.py")
            
        def sample_func(x): 
            return x - 5.0
            
        try:
            result = bisection_func(sample_func, 0.0, 10.0)
        except TypeError:
            result = bisection_func(sample_func, 0.0, 10.0, tolerance=1e-4)
            
        # Handle the returned tuple by grabbing the first item (the root)
        if isinstance(result, tuple):
            root = result[0]
        else:
            root = result
            
        self.assertAlmostEqual(root, 5.0, places=2)

if __name__ == '__main__':
    unittest.main()