import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_cleaning import load_and_clean_data

class TestSimulationPipeline(unittest.TestCase):
    
    def test_pipeline_load_shapes(self):
        """Validates that loaded raw dataset shapes are row-populated and clean."""
        cleaned_df = load_and_clean_data()
        
        self.assertFalse(cleaned_df.empty, "The final merged dataset is completely empty!")
        self.assertIn('zone_id', cleaned_df.columns, "Missing zone information columns!")

if __name__ == '__main__':
    unittest.main()