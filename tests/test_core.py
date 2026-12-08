from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from chord.checkpoint import CHECKPOINT_FORMAT_VERSION, load_checkpoint  # noqa: E402
from chord.model import CHORD  # noqa: E402
from chord.payload import bits_per_fsq_position, summarize_payload  # noqa: E402
from chord.quantization import FiniteScalarQuantizer  # noqa: E402
from smoke_test import tiny_configs  # noqa: E402


class QuantizationTest(unittest.TestCase):
    def test_indices_round_trip(self) -> None:
        quantizer = FiniteScalarQuantizer((8, 5, 5))
        values = torch.randn(3, 3, 11)
        codes, indices = quantizer(values)
        restored = quantizer.indices_to_codes(indices)
        self.assertTrue(torch.equal(codes.detach(), restored))
        self.assertEqual(bits_per_fsq_position((8, 5, 5)), 8)


class ModelTest(unittest.TestCase):
    def test_forward_encode_decode_and_rate(self) -> None:
        _dataset, experiment = tiny_configs()
        model = CHORD(experiment)
        inputs = {
            "accelerometer": torch.randn(2, 3, 64),
            "temperature": torch.randn(2, 1, 32),
        }
        output = model(inputs, prefix_lengths={"accelerometer": 1, "temperature": 2})
        self.assertEqual(output.reconstructions["accelerometer"].shape, (2, 3, 64))
        self.assertEqual(output.active_scales["accelerometer"], (4,))
        self.assertEqual(output.active_scales["temperature"], (2, 1))

        payload = model.encode(inputs)
        reconstruction = model.decode(payload)
        self.assertEqual(reconstruction["temperature"].shape, (2, 1, 32))
        summary = summarize_payload(payload, experiment)
        self.assertGreater(summary.compression_ratio, 0)

    def test_native_checkpoint_round_trip(self) -> None:
        _dataset, experiment = tiny_configs()
        source = CHORD(experiment)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            torch.save(
                {
                    "format_version": CHECKPOINT_FORMAT_VERSION,
                    "model_state_dict": source.state_dict(),
                },
                path,
            )
            restored = CHORD(experiment)
            load_checkpoint(restored, path)
        for expected, actual in zip(source.parameters(), restored.parameters()):
            self.assertTrue(torch.equal(expected, actual))

    def test_checkpoint_format_is_required(self) -> None:
        _dataset, experiment = tiny_configs()
        model = CHORD(experiment)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            torch.save({"model_state_dict": model.state_dict()}, path)
            with self.assertRaises(ValueError):
                load_checkpoint(model, path)


if __name__ == "__main__":
    unittest.main()
