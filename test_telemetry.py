import unittest
import numpy as np
from telemetry import dataset
class DataTests(unittest.TestCase):
    def test_shapes(self):
        a,b,c,d=dataset();self.assertEqual(a.shape,(1200,1,64));self.assertEqual(b.shape,(300,1,64))
    def test_class_balance(self):
        a,b,c,d=dataset();self.assertEqual(np.bincount(d).tolist(),[75]*4)
    def test_normalization(self):
        a,b,c,d=dataset();self.assertAlmostEqual(float(a.mean()),0,places=5);self.assertAlmostEqual(float(a.std()),1,places=5)
    def test_repeatability(self):
        self.assertTrue(np.array_equal(dataset()[0],dataset()[0]))
if __name__=="__main__":unittest.main()
