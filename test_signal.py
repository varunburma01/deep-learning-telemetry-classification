import unittest
import numpy as np
import torch
from test_external_benchmark import ExternalBenchmarkTests
from train import generate, CNN, LENGTH

class SignalChecks(unittest.TestCase):
    def test_shape_balance(self):
        x,y=generate(10,101)
        self.assertEqual(x.shape,(40,LENGTH))
        np.testing.assert_array_equal(np.bincount(y),[10,10,10,10])
        self.assertTrue(np.isfinite(x).all())
    def test_reproducible(self):
        x,y=generate(20,101); x2,y2=generate(20,101)
        np.testing.assert_array_equal(x,x2)
        np.testing.assert_array_equal(y,y2)
    def test_disjoint(self):
        x,_=generate(20,101); x2,_=generate(20,202)
        self.assertFalse(set(map(bytes,x)).intersection(map(bytes,x2)))
    def test_output_shape(self):
        self.assertEqual(tuple(CNN()(torch.zeros(4,1,LENGTH)).shape),(4,4))
    def test_gradient(self):
        model=CNN(); logits=model(torch.randn(4,1,LENGTH))
        loss=torch.nn.CrossEntropyLoss()(logits,torch.arange(4)); loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
if __name__=="__main__": unittest.main(verbosity=2)
