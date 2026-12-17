"""Local-only tests for pinned, byte-preserving CC12M shard preparation."""

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch

from PIL import Image
import webdataset as wds


spec = importlib.util.spec_from_file_location(
    "cc12m_setup", Path(__file__).resolve().parents[1] / "scripts/data/setup_cc12m.py")
setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup)


class ShardHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.requests.append((self.path, self.headers.get("Range")))
        content = self.server.payloads.get(self.path)
        if content is None:
            self.send_error(404)
            return
        offset = 0
        if self.headers.get("Range"):
            offset = int(self.headers["Range"].removeprefix("bytes=").split("-")[0])
        self.send_response(206 if offset else 200)
        if offset:
            self.send_header("Content-Range", f"bytes {offset}-{len(content)-1}/{len(content)}")
        self.send_header("Content-Length", str(len(content) - offset))
        self.end_headers()
        self.wfile.write(content[offset:])

    def log_message(self, *args):
        pass


class CC12MSetupTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "cc12m"
        self.root.mkdir()
        (self.root / "manifests").mkdir()
        image = io.BytesIO()
        Image.new("RGB", (12, 8), "orange").save(image, format="JPEG")
        self.jpeg = image.getvalue()
        self.payloads = {}
        self.rows = []
        for shard in range(3):
            buffer = io.BytesIO()
            with tarfile.open(fileobj=buffer, mode="w") as archive:
                for sample in range(2):
                    key = f"{shard:04d}-{sample}"
                    members = {"jpg": self.jpeg, "txt": f"caption {key}".encode(),
                               "json": json.dumps({"key": key}).encode()}
                    for extension, content in members.items():
                        member = tarfile.TarInfo(f"{key}.{extension}")
                        member.size = len(content)
                        archive.addfile(member, io.BytesIO(content))
            name = f"cc12m-train-{shard:04d}.tar"
            content = buffer.getvalue()
            self.payloads["/" + name] = content
            self.rows.append({"name": name, "bytes": len(content), "samples": 2,
                              "sha256": hashlib.sha256(content).hexdigest()})
        self.catalog = {"repo": setup.REPO, "revision": setup.REVISION, "shards": self.rows}
        (self.root / "source.json").write_text(json.dumps(self.catalog))
        # Tiny release totals exercise validation without accepting a different identity.
        for name, value in (("SHARD_COUNT", 3), ("SAMPLE_COUNT", 6),
                            ("TOTAL_BYTES", sum(row["bytes"] for row in self.rows))):
            patcher = patch.object(setup, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def serve(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), ShardHandler)
        server.payloads = self.payloads
        server.requests = []
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def stop():
            server.shutdown()
            server.server_close()
            thread.join()

        self.addCleanup(stop)
        return server, f"http://127.0.0.1:{server.server_port}"

    @unittest.skipUnless(shutil.which("curl"), "real curl is required")
    def test_real_download_preserves_bytes_pairing_and_offline_rerun(self):
        server, source = self.serve()
        with patch.object(setup, "SOURCE", source):
            result = setup.prepare(self.root, [0, 1, 2], workers=2)
        self.assertEqual(len(server.requests), 3)
        self.assertTrue(result["complete_release"])
        self.assertEqual(result["samples"], 6)
        for row in self.rows:
            path = self.root / row["name"]
            self.assertEqual(path.read_bytes(), self.payloads["/" + row["name"]])
            self.assertEqual(setup.sha256(path), row["sha256"])
            samples = list(wds.WebDataset(str(path), shardshuffle=False).to_tuple("jpg", "txt", "json"))
            self.assertEqual(len(samples), 2)
            for jpg, caption, metadata in samples:
                key = json.loads(metadata)["key"]
                self.assertEqual(jpg, self.jpeg)
                self.assertEqual(caption.decode(), "caption " + key)
            decoded = list(wds.WebDataset(str(path), shardshuffle=False)
                           .decode("pilrgb").to_tuple("jpg", "txt"))
            self.assertEqual(decoded[0][0].size, (12, 8))
        self.assertFalse(list(self.root.glob("*.part")))
        with patch.object(setup, "read_url_json", side_effect=AssertionError("network")), \
                patch.object(setup.subprocess, "run", side_effect=AssertionError("curl")):
            self.assertEqual(setup.prepare(self.root, [0, 1, 2], offline=True, verify=True), result)

    def test_corrupt_existing_shard_preserves_previous_manifest_and_bytes(self):
        previous = b'{"previous_dataset": true}\n'
        manifest = self.root / "manifests" / "dataset.json"
        manifest.write_bytes(previous)
        row = self.rows[0]
        path = self.root / row["name"]
        content = bytearray(self.payloads["/" + row["name"]])
        content[100] ^= 1  # Same length: size-only validation must not pass.
        path.write_bytes(content)
        with patch.object(setup.subprocess, "run", side_effect=AssertionError("curl")):
            with self.assertRaisesRegex(ValueError, "SHA256"):
                setup.prepare(self.root, [0], offline=True, verify=True)
        self.assertEqual(path.read_bytes(), content)
        self.assertEqual(manifest.read_bytes(), previous)
        self.assertFalse(path.with_suffix(".verified.json").exists())

    def test_subset_reports_only_selected_pairs_and_native_paths(self):
        for row in self.rows:
            (self.root / row["name"]).write_bytes(self.payloads["/" + row["name"]])
        result = setup.prepare(self.root, [0, 2], offline=True)
        self.assertFalse(result["complete_release"])
        self.assertEqual(result["samples"], 4)
        self.assertEqual(result["bytes"], self.rows[0]["bytes"] + self.rows[2]["bytes"])
        args = result["openclip_args"]
        self.assertEqual(args[args.index("--train-num-samples") + 1], "4")
        self.assertEqual(args[args.index("--train-data") + 1], "::".join(
            str(self.root / self.rows[i]["name"]) for i in (0, 2)))
        contiguous = setup.prepare(self.root, [1, 2], offline=True)
        self.assertIn("{0001..0002}", contiguous["openclip_args"][3])

    def test_bad_download_never_publishes_manifest_or_final_tar(self):
        previous = b'{"previous_dataset": true}\n'
        (self.root / "manifests" / "dataset.json").write_bytes(previous)
        row = self.rows[0]
        payload = bytearray(self.payloads["/" + row["name"]])
        payload[100] ^= 1
        self.payloads["/" + row["name"]] = bytes(payload)
        server, source = self.serve()
        with patch.object(setup, "SOURCE", source):
            with self.assertRaisesRegex(ValueError, "verification"):
                setup.prepare(self.root, [0])
        self.assertEqual(len(server.requests), 1)
        path = self.root / row["name"]
        self.assertFalse(path.exists())
        self.assertEqual(path.with_suffix(".tar.part").read_bytes(), payload)
        self.assertEqual((self.root / "manifests" / "dataset.json").read_bytes(), previous)

    @unittest.skipUnless(shutil.which("curl"), "real curl is required")
    def test_partial_download_resumes_via_http_range(self):
        server, source = self.serve()
        row = self.rows[0]
        path = self.root / row["name"]
        prefix = self.payloads["/" + row["name"]][:1234]
        path.with_suffix(".tar.part").write_bytes(prefix)
        with patch.object(setup, "SOURCE", source):
            setup.prepare(self.root, [0])
        self.assertEqual(server.requests, [("/" + row["name"], "bytes=1234-")])
        self.assertEqual(path.read_bytes(), self.payloads["/" + row["name"]])
        self.assertFalse(path.with_suffix(".tar.part").exists())

    def test_dry_run_does_not_create_directory_or_touch_network(self):
        missing = self.root / "not-created"
        with patch.object(setup, "read_url_json", side_effect=AssertionError("network")), \
                patch.object(setup.subprocess, "run", side_effect=AssertionError("curl")):
            setup.main(["--data-dir", str(missing), "--dry-run"])
        self.assertFalse(missing.exists())

    def test_catalog_rejects_identity_missing_duplicate_and_bad_totals(self):
        self.assertIs(setup.validate_catalog(self.catalog), self.catalog)
        for field in ("repo", "revision"):
            invalid = dict(self.catalog, **{field: "untrusted"})
            with self.assertRaises(ValueError):
                setup.validate_catalog(invalid)
        for rows in (self.rows[:-1], [self.rows[0], self.rows[0], self.rows[2]],
                     [dict(self.rows[0], samples=3), *self.rows[1:]],
                     [dict(self.rows[0], sha256="invalid"), *self.rows[1:]]):
            with self.assertRaises(ValueError):
                setup.validate_catalog(dict(self.catalog, shards=rows))


if __name__ == "__main__":
    unittest.main()
