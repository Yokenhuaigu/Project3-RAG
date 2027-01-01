"""用小型离线分卷测试底座安装，避免下载实际模型。"""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from scripts import download_base


def metadata(data):
    return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


class BaseInstallTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.base = self.root / "base"
        self.config = b'{"model_type":"qwen3_5"}'
        self.source = [b"first", b"second"]
        self.manifest = {
            "release": "test",
            "files": {"config.json": metadata(self.config)},
            "weight": {"name": "model.safetensors", **metadata(b"".join(self.source))},
            "parts": [],
        }
        for i, data in enumerate(self.source):
            path = self.root / f"{i}.zip"
            with ZipFile(path, "w") as archive:
                if not i:
                    archive.writestr("config.json", self.config)
                archive.writestr("weights.bin", data)
            self.manifest["parts"].append({"name": path.name, **metadata(path.read_bytes())})

    def fetch(self, root, group, item, *, target):
        target.write_bytes((root / item["name"]).read_bytes())

    def test_install_skip_and_repair(self):
        with patch.object(download_base, "receive", side_effect=self.fetch) as fetch:
            download_base.install(self.root, self.manifest)
            self.assertEqual((self.base / "model.safetensors").read_bytes(), b"firstsecond")
            fetch.reset_mock()
            download_base.install(self.root, self.manifest)
            fetch.assert_not_called()
            (self.base / "config.json").unlink()
            download_base.install(self.root, self.manifest)
            self.assertEqual(fetch.call_count, 1)
            self.assertEqual((self.base / "config.json").read_bytes(), self.config)

    def test_invalid_merge_is_not_installed(self):
        self.manifest["weight"]["sha256"] = "0" * 64
        with patch.object(download_base, "receive", side_effect=self.fetch), self.assertRaises(ValueError):
            download_base.install(self.root, self.manifest)
        self.assertFalse((self.base / "model.safetensors").exists())
        self.assertFalse((self.base / "config.json").exists())

    def test_preserve_existing_data(self):
        self.base.mkdir()
        path = self.base / "config.json"
        path.write_bytes(b"edited")
        with patch.object(download_base, "receive") as fetch, self.assertRaises(ValueError):
            download_base.install(self.root, self.manifest)
        fetch.assert_not_called()
        self.assertEqual(path.read_bytes(), b"edited")
