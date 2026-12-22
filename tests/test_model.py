import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from signsight.model import TrafficSignCNN

class TrafficSignCNNTests(unittest.TestCase):
    def test_output_shape_for_batch(self):
        model = TrafficSignCNN(num_classes=43)
        output = model(torch.randn(2, 3, 64, 64))
        self.assertEqual(tuple(output.shape), (2, 43))

    def test_custom_class_count(self):
        model = TrafficSignCNN(num_classes=5)
        output = model(torch.randn(1, 3, 64, 64))
        self.assertEqual(tuple(output.shape), (1, 5))

if __name__ == "__main__":
    unittest.main()
