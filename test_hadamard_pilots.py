"""CPU checks for pilot energy, channel recovery and estimation noise."""
import unittest
import torch
from Channel_function_gpu import SystemConfig, hadamard_pilot_matrix, estimate_hadamard_channel


class HadamardPilotTests(unittest.TestCase):
    def test_default_total_rf_power(self):
        config = SystemConfig(device=torch.device("cpu"))
        x = hadamard_pilot_matrix(config.U, config.pilot_power_mode, config.device, torch.complex128)
        rf_power = 10 ** (config.Pu_dBm / 10) * x.abs().square()
        torch.testing.assert_close(rf_power, torch.full((8, 8), 1.25, dtype=torch.float64))
        torch.testing.assert_close(rf_power.sum(0), torch.full((8,), 10.0, dtype=torch.float64))
        noise = torch.randn(2, 8, 3, 11, dtype=torch.complex128)
        error = estimate_hadamard_channel(torch.zeros_like(noise), noise)
        torch.testing.assert_close(error.abs().square().sum(), noise.abs().square().sum())

    def test_energy_and_noiseless_recovery(self):
        g = torch.Generator().manual_seed(17)
        h = torch.randn(2, 8, 3, 11, generator=g, dtype=torch.complex128)
        for mode, total in [("per_antenna", 8), ("total", 1)]:
            x = hadamard_pilot_matrix(8, mode, h.device, h.dtype)
            torch.testing.assert_close(x.abs().square().sum(0), torch.full((8,), float(total), dtype=torch.float64))
            recovered = estimate_hadamard_channel(h, torch.zeros_like(h), mode)
            torch.testing.assert_close(recovered, h, atol=1e-14, rtol=1e-14)

    def test_noise_variance(self):
        g = torch.Generator().manual_seed(29)
        noise = torch.randn(4, 8, 3, 4096, generator=g, dtype=torch.complex128)
        for mode, expected in [("per_antenna", 1 / 8), ("total", 1)]:
            error = estimate_hadamard_channel(torch.zeros_like(noise), noise, mode)
            self.assertAlmostEqual(error.abs().square().mean().item(), expected, delta=expected * 0.015)

    def test_invalid_configuration(self):
        for u, mode in [(6, "per_antenna"), (8, "typo")]:
            with self.assertRaises(ValueError):
                hadamard_pilot_matrix(u, mode, "cpu", torch.complex128)


if __name__ == "__main__":
    unittest.main()
