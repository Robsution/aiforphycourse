import unittest

import numpy as np
import torch

from ligo import KANAutoencoder, KANLayer, LATENT, WINDOW, prepare_strain


class LigoTests(unittest.TestCase):
    def test_layer(self) -> None:
        """Check midpoint interpolation, addition of edges, and clipping."""
        layer = KANLayer(2, 1)
        with torch.no_grad():
            layer.coefficients[0, 0] = layer.knots
            layer.coefficients[0, 1] = 2 * layer.knots
        samples = torch.tensor([[0.5, 1.5], [5.0, -5.0]])
        torch.testing.assert_close(layer(samples), torch.tensor([[3.5], [-4.0]]))

    def test_bottleneck(self) -> None:
        """Check the encoder and decoder sizes."""
        model = KANAutoencoder()
        encoded = model.encoder(torch.zeros(3, WINDOW))
        self.assertEqual(encoded.shape, (3, LATENT))
        self.assertEqual(model.decoder(encoded).shape, (3, WINDOW))

    def test_strain_split(self) -> None:
        """Changing held-out data should leave the training array the same."""
        rng = np.random.default_rng(1)
        strain = rng.normal(size=32 * 4096)
        train, test, rate = prepare_strain(strain, 4096)
        strain[14 * 4096:] *= 2
        train_again, test_again, _ = prepare_strain(strain, 4096)
        np.testing.assert_array_equal(train, train_again)
        self.assertEqual((rate, len(train), len(test)), (1024, 12 * 1024, 16 * 1024))
        self.assertGreater(np.linalg.norm(test_again - test), 1)
        with self.assertRaises(ValueError):
            prepare_strain(strain, 1024)


if __name__ == "__main__":
    unittest.main()
