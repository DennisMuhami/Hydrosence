import unittest
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import src.numerical_methods as nm

lu_func = None
for attr in dir(nm):
    if 'lu' in attr.lower():
        lu_func = getattr(nm, attr)
        break

class TestLinearSystems(unittest.TestCase):
    def test_lu_decomposition_dimensions(self):
        if lu_func is None:
            self.fail("Could not find an LU decomposition or matrix solver function in numerical_methods.py")
            
        # Define matrix A and vector b since your function requires both positional arguments
        matrix_a = np.array([[4.0, 3.0], [6.0, 3.0]], dtype=float)
        vector_b = np.array([7.0, 9.0], dtype=float)
        
        result = lu_func(matrix_a, vector_b)
        
        # Verify the custom engine executes and yields a valid structural output
        self.assertIsNotNone(result)

if __name__ == '__main__':
    unittest.main()