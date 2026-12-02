"""Tests for compiled_fetch. No third party packages and no real network: fake openers, a fake clock, a local server."""

import gzip
import hashlib
import http.server
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from halo.runtime import compiled_fetch as cf

DATA = os.urandom(3 * cf.CHUNK + 17)
ITEM = cf.Download("https://example.invalid/blob.bin", hashlib.sha256(DATA).hexdigest(), "blob.bin")


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class Resp(io.BytesIO):
    """A response whose reads advance a fake clock, so a link speed is a number of seconds per chunk."""

    def __init__(self, data, clock=None, seconds_per_read=0.0):
        super().__init__(data)
        self.clock, self.spr = clock, seconds_per_read

    def read(self, n=-1):
        if self.clock:
            self.clock.now += self.spr
        return super().read(n)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def opener(*script):
    """Each call takes the next script item: bytes, an exception to raise, or a callable returning a response."""
    calls = []

    def open_url(url, timeout):
        calls.append((url, timeout))
        item = script[min(len(calls), len(script)) - 1]
        if isinstance(item, BaseException):
            raise item
        return item() if callable(item) else Resp(item)

    open_url.calls = calls
    return open_url


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.clock = FakeClock()
        self.sleeps = []

    def net(self, *script, **kw):
        return dict(open_url=opener(*script), sleep=self.sleeps.append, clock=self.clock, **kw)

    def ensure(self, build, downloads=(), **kw):
        err = io.StringIO()
        res = cf.ensure(self.tmp / "scratch", "k1", build, downloads, stream=err, **kw)
        return res, err.getvalue()


def good_build(work, files, budget):
    out = work / "lib.so"
    out.write_bytes(b"x")
    return out


class FetchTests(Base):
    def test_fetch_verifies_and_reuses(self):
        n = self.net(DATA)
        b = cf.Budget(100, self.clock)
        p = cf.fetch(ITEM, self.tmp, b, open_url=n["open_url"])
        self.assertEqual(p.read_bytes(), DATA)
        cf.fetch(ITEM, self.tmp, b, open_url=n["open_url"])
        self.assertEqual(len(n["open_url"].calls), 1)

    def test_timeout_then_retry_succeeds(self):
        n = self.net(TimeoutError("read timed out"), DATA)
        p = cf.fetch(ITEM, self.tmp, cf.Budget(100, self.clock), open_url=n["open_url"], sleep=self.sleeps.append)
        self.assertTrue(p.exists())
        self.assertEqual(len(n["open_url"].calls), 2)
        self.assertEqual(self.sleeps, [2.0])
        self.assertEqual(n["open_url"].calls[0][1], cf.STALL_S)

    def test_retries_exhausted(self):
        n = self.net(TimeoutError("read timed out"))
        with self.assertRaisesRegex(cf.Fallback, "failed after 3 attempts.*TimeoutError"):
            cf.fetch(ITEM, self.tmp, cf.Budget(100, self.clock), open_url=n["open_url"], sleep=self.sleeps.append)
        self.assertEqual(len(n["open_url"].calls), 3)

    def test_bad_checksum_retries_then_fails(self):
        n = self.net(b"wrong bytes")
        with self.assertRaisesRegex(cf.Fallback, "checksum mismatch"):
            cf.fetch(ITEM, self.tmp, cf.Budget(100, self.clock), open_url=n["open_url"], sleep=self.sleeps.append)
        self.assertEqual(len(n["open_url"].calls), 3)
        self.assertFalse((self.tmp / ITEM.name).exists())

    def test_bad_checksum_then_good(self):
        n = self.net(b"wrong bytes", DATA)
        p = cf.fetch(ITEM, self.tmp, cf.Budget(100, self.clock), open_url=n["open_url"], sleep=self.sleeps.append)
        self.assertEqual(p.read_bytes(), DATA)

    def test_slow_link_falls_back_without_retry(self):
        n = self.net(lambda: Resp(DATA, self.clock, 1.0))  # about 1 MB per second, half the floor
        with self.assertRaisesRegex(cf.Fallback, "slow link.*floor 2 MB/s"):
            cf.fetch(ITEM, self.tmp, cf.Budget(100, self.clock), open_url=n["open_url"], sleep=self.sleeps.append)
        self.assertEqual(len(n["open_url"].calls), 1)

    def test_five_mb_per_second_stays_compiled(self):
        n = self.net(lambda: Resp(DATA, self.clock, 0.2))  # about 5 MB per second
        self.assertTrue(
            cf.fetch(ITEM, self.tmp, cf.Budget(100, self.clock), open_url=n["open_url"], probe_s=0.2).exists()
        )
        res, _ = self.ensure(good_build, [ITEM], **self.net(lambda: Resp(DATA, self.clock, 0.2)))
        self.assertTrue(res.compiled)

    def test_link_at_the_floor_passes(self):
        n = self.net(lambda: Resp(DATA, self.clock, 0.05))  # about 20 MB per second
        self.assertTrue(
            cf.fetch(ITEM, self.tmp, cf.Budget(100, self.clock), open_url=n["open_url"], probe_s=0.2).exists()
        )

    def test_budget_ends_a_download(self):
        n = self.net(lambda: Resp(DATA, self.clock, 0.01))
        with self.assertRaisesRegex(cf.Fallback, "budget ran out"):
            cf.fetch(ITEM, self.tmp, cf.Budget(0.02, self.clock), open_url=n["open_url"])

    def test_unpacked_checksum_survives_recompression(self):
        raw = b"tar bytes " * 1000
        item = cf.Download("https://example.invalid/s.tgz", hashlib.sha256(raw).hexdigest(), "s.tgz", unpacked=True)
        n = self.net(gzip.compress(raw, 1))
        self.assertTrue(cf.fetch(item, self.tmp, cf.Budget(100, self.clock), open_url=n["open_url"]).exists())

    def test_refuses_other_schemes(self):
        bad = cf.Download("file:///etc/passwd", "0" * 64, "p")
        with self.assertRaisesRegex(cf.Fallback, "scheme"):
            cf.fetch(bad, self.tmp, cf.Budget(10, self.clock))

    def test_local_server_slow_link(self):
        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                try:
                    for _ in range(40):
                        self.wfile.write(b"x" * 1024)
                        self.wfile.flush()
                        time.sleep(0.05)
                except OSError:
                    pass

            def log_message(self, *a):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        item = cf.Download(f"http://127.0.0.1:{srv.server_port}/x", "0" * 64, "x")
        with self.assertRaisesRegex(cf.Fallback, "slow link"):  # about 20 KB/s against a 1 MB/s floor
            cf.fetch(item, self.tmp, cf.Budget(30), floor=1e6, probe_s=0.3)


class RunTests(Base):
    def test_nonzero_exit_names_the_command(self):
        with self.assertRaisesRegex(cf.Fallback, "exited 3: boom"):
            cf.run([sys.executable, "-c", "import sys;sys.stderr.write('boom');sys.exit(3)"], cf.Budget(30))

    def test_timeout_is_the_budget(self):
        with self.assertRaisesRegex(cf.Fallback, "budget"):
            cf.run([sys.executable, "-c", "import time;time.sleep(10)"], cf.Budget(0.5))

    def test_missing_command(self):
        with self.assertRaisesRegex(cf.Fallback, "cannot run"):
            cf.run(["/no/such/compiler"], cf.Budget(5))

    @unittest.skipUnless(shutil.which("cc") or shutil.which("gcc"), "no C compiler here")
    def test_compiler_failure_and_success(self):
        bad, good = self.tmp / "bad.c", self.tmp / "good.c"
        bad.write_text("int f( { return 1 }\n")
        good.write_text("int f(void) { return 7; }\n")
        with self.assertRaisesRegex(cf.Fallback, "exited 1"):
            cf.compile_c([bad], self.tmp / "bad.so", cf.Budget(30))
        out = cf.compile_c([good], self.tmp / "good.so", cf.Budget(30))
        self.assertTrue(out.is_file())

    def test_no_compiler(self):
        with mock.patch.dict(os.environ, {"PATH": str(self.tmp)}):
            os.environ.pop("CC", None)
            with self.assertRaisesRegex(cf.Fallback, "no C compiler"):
                cf.compile_c([self.tmp / "a.c"], self.tmp / "a.so", cf.Budget(5))


class EnsureTests(Base):
    def test_compiled_run_is_recorded_and_reused(self):
        calls = []

        def build(work, files, budget):
            calls.append(1)
            return good_build(work, files, budget)

        res, err = self.ensure(build, [ITEM], **self.net(DATA))
        self.assertTrue(res.compiled)
        self.assertTrue(res.artifact.is_file())
        rec = json.loads(err.split(cf.STATUS_KEY + " ", 1)[1])
        self.assertEqual((rec["mode"], rec["reused"]), ("compiled", False))
        self.assertNotIn("WARNING", err)
        res2, err2 = self.ensure(build, [ITEM], **self.net(TimeoutError("must not be called")))
        self.assertEqual(calls, [1])
        self.assertTrue(res2.compiled and res2.reused)
        self.assertEqual(res2.artifact, res.artifact)
        self.assertEqual(json.loads(err2.split(cf.STATUS_KEY + " ", 1)[1])["reused"], True)

    def test_bad_checksum_gives_loud_stock_fallback(self):
        res, err = self.ensure(good_build, [ITEM], **self.net(b"wrong"))
        self.assertEqual((res.mode, res.compiled), ("stock fallback", False))
        self.assertEqual(err.count("\n"), 1)
        self.assertRegex(err, r"WARNING k1 fell back to the STOCK path \(.*checksum mismatch.*\)")
        status = json.loads((self.tmp / "scratch" / "k1" / cf.STATUS_FILE).read_text())
        self.assertEqual(status["mode"], "stock fallback")
        self.assertIn("checksum mismatch", status["reason"])

    def test_slow_link_gives_stock_fallback(self):
        res, err = self.ensure(good_build, [ITEM], **self.net(lambda: Resp(DATA, self.clock, 1.0)))
        self.assertFalse(res.compiled)
        self.assertIn("slow link", res.reason)

    def test_compiler_failure_gives_stock_fallback(self):
        def build(work, files, budget):
            cf.run([sys.executable, "-c", "import sys;sys.exit(1)"], budget)

        res, err = self.ensure(build)
        self.assertFalse(res.compiled)
        self.assertIn("exited 1", res.reason)
        self.assertEqual(list((self.tmp / "scratch").glob("*.work-*")), [])

    def test_build_that_makes_nothing_or_crashes(self):
        res, _ = self.ensure(lambda w, f, b: w / "missing.so")
        self.assertIn("no artifact", res.reason)
        shutil.rmtree(self.tmp / "scratch")

        def crash(work, files, budget):
            raise KeyError("oops")

        res, _ = self.ensure(crash)
        self.assertIn("KeyError", res.reason)

    def test_fallback_is_sticky_until_retry_failed(self):
        calls = []
        self.ensure(lambda w, f, b: calls.append(1) or (_ for _ in ()).throw(cf.Fallback("first")))
        res, err = self.ensure(good_build)
        self.assertEqual((res.mode, res.reused, res.reason), ("stock fallback", True, "first"))
        self.assertIn("WARNING", err)
        res, _ = self.ensure(good_build, retry_failed=True)
        self.assertTrue(res.compiled)

    def test_budget_bounds_the_whole_call(self):
        def build(work, files, budget):
            cf.run([sys.executable, "-c", "import time;time.sleep(10)"], budget)

        t = time.monotonic()
        res, _ = self.ensure(build, budget_s=0.5, clock=time.monotonic)
        self.assertFalse(res.compiled)
        self.assertLess(time.monotonic() - t, 5)

    def test_scratch_must_be_outside_repo(self):
        with self.assertRaises(ValueError):
            cf.ensure(self.tmp / "repo" / "scratch", "k", good_build, repo=self.tmp / "repo")

    def test_budget_fits_the_clock(self):
        self.assertLessEqual(cf.BASE_RUN_S + cf.BUDGET_S + cf.MARGIN_S, cf.CLOCK_S)
        total = 127_241_752 + 1_614_480 + 21_123_691
        self.assertEqual(cf.FLOOR_BPS, 2_000_000)
        self.assertLess(total / cf.FLOOR_BPS, 80)  # the downloads at the floor take 75 s of the 600 s budget


class RustInstallTests(Base):
    def test_components_merge_into_one_prefix(self):
        def archive(name, comp, rel):
            src = self.tmp / "src" / name
            (src / comp / Path(rel).parent).mkdir(parents=True)
            (src / comp / rel).write_text(name)
            (src / "components").write_text(comp + "\n")
            path = self.tmp / f"{name}.tar.xz"
            with tarfile.open(path, "w:xz") as tf:
                tf.add(src, arcname=name)
            return path

        a = archive("rustc-9", "rustc", "bin/rustc")
        b = archive("cargo-9", "cargo", "bin/cargo")
        cargo = cf.install_rust([a, b], self.tmp / "prefix")
        self.assertEqual(cargo.read_text(), "cargo-9")
        self.assertEqual((self.tmp / "prefix" / "bin" / "rustc").read_text(), "rustc-9")

    def test_pins_are_complete(self):
        self.assertEqual(len(cf.RUST_TOOLCHAIN), 3)
        for d in (*cf.RUST_TOOLCHAIN, cf.TOKENIZERS_SOURCE):
            self.assertEqual(len(d.sha256), 64)
            self.assertTrue(d.url.startswith("https://"))


if __name__ == "__main__":
    unittest.main()
