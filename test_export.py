"""Read browser-generated TIFFs with the same Python reader used for repairs."""

import io
import json
import shutil
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from repair import read_mesh


@unittest.skipUnless(shutil.which("node"), "requires Node.js 20 or newer")
class TestExport(unittest.TestCase):
    def test_zip_retains_original_and_only_selected_edits(self):
        js = Path(__file__).with_name("segment.js").read_text(encoding="utf-8")
        trial = """
const document = {getElementById: () => ({textContent: "MIT"})};
const mesh = new Float32Array([5,6,7, 7,6,7, 9,6,7, 5,8,7, 7,8,7, -1,-1,-1]);
const groups = new Uint16Array([0,2,0,0,3,0]);
const out = segmentFile({id:"example", w:3, h:2}, mesh, groups, new Set([3]));
out.arrayBuffer().then(bytes => process.stdout.write(Buffer.from(bytes)));
"""
        data = subprocess.check_output(["node", "-"], input=(js + trial).encode())
        with (
            tempfile.TemporaryDirectory() as temp,
            zipfile.ZipFile(io.BytesIO(data)) as archive,
        ):
            root = Path(temp) / "example-reviewed"
            root.mkdir()
            self.assertIsNone(archive.testzip())
            selection = json.loads(archive.read("selection.json"))
            self.assertEqual(selection, {"id": "example", "components": [3]})
            for name in ("meta.json", "x.tif", "y.tif", "z.tif"):
                (root / name).write_bytes(archive.read(f"{root.name}/{name}"))
            grid, meta = read_mesh(root)
        self.assertEqual(meta["bbox"], [[5, 6, 7], [9, 8, 7]])
        np.testing.assert_array_equal(grid[0], [[5, 6, 7], [-1, -1, -1], [9, 6, 7]])
        np.testing.assert_array_equal(grid[1], [[5, 8, 7], [7, 8, 7], [-1, -1, -1]])
