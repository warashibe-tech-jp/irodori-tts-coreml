import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "Scripts"), str(ROOT / "Conversion" / "V5")]

try:
    import numpy as np
    import pack_compact
except ImportError:
    np = None
import stage_v5_models


@unittest.skipIf(np is None, "NumPy is not installed")
class CompactV5Tests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source = self.root / "Models-INT8"
        weights = self.source / "dit.mlmodelc" / "weights"
        weights.mkdir(parents=True)
        (weights / "weight.bin").write_bytes(b"dit")
        random = np.random.default_rng(7)
        self.tables = {}
        for name in pack_compact.EMBEDDINGS:
            table = (random.standard_normal((9, pack_compact.WIDTH)) * 0.3).astype("<f2")
            table[4] = 0
            table.tofile(self.source / f"{name}.f2")
            self.tables[name] = table.astype(np.float32)
        self.duration = random.standard_normal(1000).astype("<f4")
        self.duration.tofile(self.source / "duration-weights.f32")
        (self.source / "tokenizer.json").write_text("{}")
        (self.source / ".DS_Store").write_text("private")
        (self.source / "manifest.json").write_text(json.dumps({
            "version": 2, "textTokenCapacity": 64, "weightFormat": "int8",
            "sharedDiTSHA256": hashlib.sha256(b"dit").hexdigest(),
        }))

    def tearDown(self):
        self.temporary.cleanup()

    def test_compact_files_follow_the_runtime_format(self):
        output = self.root / "compact"
        report = pack_compact.pack(self.source, output)
        self.assertEqual(sorted(path.name for path in output.iterdir()), [
            "dit.mlmodelc", "duration-weights.f16", "manifest.json",
            "style-embeddings.q8", "text-embeddings.q8", "tokenizer.json",
        ])
        for name, expected in self.tables.items():
            data = (output / f"{name}.q8").read_bytes()
            self.assertEqual(data[:4], b"IRQ8")
            version, rows, width = struct.unpack_from("<3I", data, 4)
            self.assertEqual((version, rows, width), (1, 9, pack_compact.WIDTH))
            self.assertEqual(len(data), 16 + rows * (4 + width))
            scales = np.frombuffer(data, "<f4", rows, 16)
            values = np.frombuffer(data, np.int8, rows * width, 16 + rows * 4).reshape(rows, width)
            restored = values.astype(np.float32) * scales[:, None]
            self.assertEqual(scales[4], 0)
            self.assertLessEqual(np.abs(restored - expected).max(), scales.max() / 2 + 1e-6)
            self.assertLess(report[f"{name}.f2"], 0.01)
        half = np.fromfile(output / "duration-weights.f16", "<f2")
        np.testing.assert_allclose(half.astype(np.float32), self.duration, rtol=1e-3, atol=1e-6)
        self.assertLess(pack_compact.size(output), pack_compact.size(self.source) * 0.55)

    def test_compact_folder_can_be_staged(self):
        output = self.root / "compact"
        pack_compact.pack(self.source, output)
        result = stage_v5_models.stage_variant(output, self.root / "payload", "int8")
        listed = json.loads((self.root / "payload" / "distribution.json").read_text())
        names = {entry["path"] for entry in listed["files"]}
        self.assertTrue({"text-embeddings.q8", "style-embeddings.q8", "duration-weights.f16"} <= names)
        self.assertFalse(names & {"text-embeddings.f2", "style-embeddings.f2", "duration-weights.f32"})
        self.assertEqual(result["bytes"], sum(entry["bytes"] for entry in listed["files"]))

    def test_incomplete_or_existing_folders_are_rejected(self):
        with self.assertRaises(FileExistsError):
            pack_compact.pack(self.source, self.source)
        (self.source / "duration-weights.f32").unlink()
        with self.assertRaises(FileNotFoundError):
            pack_compact.pack(self.source, self.root / "compact")
        self.assertFalse((self.root / "compact").exists())


if __name__ == "__main__":
    unittest.main()
