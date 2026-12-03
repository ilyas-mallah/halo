"""Tests for compiled_build: budgets, compiler calls, and ensure's reuse and loud fallback."""

import io
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from halo.runtime import compiled_build as cb


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def ensure(self, build, **kw):
        err = io.StringIO()
        res = cb.ensure(self.tmp / "scratch", "k1", build, stream=err, **kw)
        return res, err.getvalue()


def good_build(work, budget):
    out = work / "lib.bin"
    out.write_bytes(b"x")
    return out


class RunTests(Base):
    def test_nonzero_exit_names_the_command(self):
        with self.assertRaisesRegex(cb.Fallback, "exited 3: boom"):
            cb.run([sys.executable, "-c", "import sys;sys.stderr.write('boom');sys.exit(3)"], cb.Budget(30))

    def test_timeout_is_the_budget(self):
        with self.assertRaisesRegex(cb.Fallback, "budget"):
            cb.run([sys.executable, "-c", "import time;time.sleep(10)"], cb.Budget(0.5))

    def test_missing_command(self):
        with self.assertRaisesRegex(cb.Fallback, "cannot run"):
            cb.run(["/no/such/compiler"], cb.Budget(5))

    @unittest.skipUnless(shutil.which("cc") or shutil.which("gcc"), "no C compiler here")
    def test_compiler_failure_and_success(self):
        bad, good = self.tmp / "bad.c", self.tmp / "good.c"
        bad.write_text("int f( { return 1 }\n")
        good.write_text("int f(void) { return 7; }\n")
        with self.assertRaisesRegex(cb.Fallback, "exited 1"):
            cb.compile_c([bad], self.tmp / "bad.so", cb.Budget(30))
        out = cb.compile_c([good], self.tmp / "good.so", cb.Budget(30))
        self.assertTrue(out.is_file())

    def test_no_compiler(self):
        with mock.patch.dict(os.environ, {"PATH": str(self.tmp)}):
            os.environ.pop("CC", None)
            with self.assertRaisesRegex(cb.Fallback, "no C compiler"):
                cb.compile_c([self.tmp / "a.c"], self.tmp / "a.so", cb.Budget(5))


class EnsureTests(Base):
    def test_compiled_run_is_recorded_and_reused(self):
        calls = []

        def build(work, budget):
            calls.append(1)
            return good_build(work, budget)

        res, err = self.ensure(build)
        self.assertTrue(res.compiled)
        self.assertTrue(res.artifact.is_file())
        rec = json.loads(err.split(cb.STATUS_KEY + " ", 1)[1])
        self.assertEqual((rec["mode"], rec["reused"]), ("compiled", False))
        self.assertNotIn("WARNING", err)
        res2, err2 = self.ensure(build)
        self.assertEqual(calls, [1])
        self.assertTrue(res2.compiled and res2.reused)
        self.assertEqual(res2.artifact, res.artifact)
        self.assertEqual(json.loads(err2.split(cb.STATUS_KEY + " ", 1)[1])["reused"], True)

    def test_compiler_failure_gives_loud_stock_fallback(self):
        def build(work, budget):
            cb.run([sys.executable, "-c", "import sys;sys.exit(1)"], budget)

        res, err = self.ensure(build)
        self.assertEqual((res.mode, res.compiled), ("stock fallback", False))
        self.assertIn("exited 1", res.reason)
        self.assertEqual(err.count("\n"), 1)
        self.assertRegex(err, r"WARNING k1 fell back to the STOCK path \(.*exited 1.*\)")
        status = json.loads((self.tmp / "scratch" / "k1" / cb.STATUS_FILE).read_text())
        self.assertEqual(status["mode"], "stock fallback")
        self.assertEqual(list((self.tmp / "scratch").glob("*.work-*")), [])

    def test_build_that_makes_nothing_or_crashes(self):
        res, _ = self.ensure(lambda w, b: w / "missing.so")
        self.assertIn("no artifact", res.reason)

        def crash(work, budget):
            raise KeyError("oops")

        res, _ = self.ensure(crash)
        self.assertIn("KeyError", res.reason)

    def test_a_failure_is_built_again_on_the_next_call(self):
        res, _ = self.ensure(lambda w, b: (_ for _ in ()).throw(cb.Fallback("first")))
        self.assertFalse(res.compiled)
        res, err = self.ensure(good_build)
        self.assertTrue(res.compiled and not res.reused)
        self.assertNotIn("WARNING", err)

    def test_budget_bounds_the_whole_call(self):
        def build(work, budget):
            cb.run([sys.executable, "-c", "import time;time.sleep(10)"], budget)

        t = time.monotonic()
        res, _ = self.ensure(build, budget_s=0.5)
        self.assertFalse(res.compiled)
        self.assertLess(time.monotonic() - t, 5)

    def test_an_unwritable_scratch_still_announces(self):
        locked = self.tmp / "locked"
        locked.mkdir(mode=0o500)
        err = io.StringIO()
        res = cb.ensure(locked, "k1", good_build, stream=err)
        self.assertFalse(res.compiled)
        self.assertIn("fell back to the STOCK path", err.getvalue())

    def test_a_library_that_does_not_load_is_a_stock_fallback(self):
        def build(work, budget):
            (work / "lib.so").write_bytes(b"not a library")
            return work / "lib.so"

        res, err = self.ensure(build)
        self.assertFalse(res.compiled)
        self.assertIn("does not load", res.reason)

    def test_a_build_published_meanwhile_is_reused(self):
        def build(work, budget):
            other = self.tmp / "scratch" / "k1"
            other.mkdir(parents=True)
            (other / "lib.bin").write_bytes(b"theirs")
            record = {"mode": cb.COMPILED, "reason": "built", "artifact": str(other / "lib.bin")}
            (other / cb.STATUS_FILE).write_text(json.dumps(record))
            return good_build(work, budget)

        res, _ = self.ensure(build)
        self.assertTrue(res.compiled and res.reused)
        self.assertEqual(res.artifact.read_bytes(), b"theirs")
        self.assertEqual(list((self.tmp / "scratch").glob("*.work-*")), [])

    @unittest.skipUnless(hasattr(os, "memfd_create") and (shutil.which("cc") or shutil.which("gcc")), "Linux, cc")
    def test_a_library_on_a_noexec_mount_loads_through_memfd(self):
        source = self.tmp / "seven.c"
        source.write_text("int seven(void) { return 7; }\n")
        library = cb.compile_c([source], self.tmp / "seven.so", cb.Budget(30))
        real = cb.ctypes.CDLL

        def noexec(name, *args, **kw):
            if name == str(library):
                raise OSError("failed to map segment from shared object")
            return real(name, *args, **kw)

        with mock.patch.object(cb.ctypes, "CDLL", noexec):
            self.assertEqual(cb.load_library(library).seven(), 7)

    def test_a_status_record_of_another_shape_is_reused_or_built_again(self):
        res, _ = self.ensure(good_build)
        status = self.tmp / "scratch" / "k1" / cb.STATUS_FILE
        status.write_text(json.dumps({"mode": cb.COMPILED, "artifact": str(res.artifact)}))
        self.assertTrue(self.ensure(good_build)[0].reused)
        status.write_text("[]")
        again, _ = self.ensure(good_build)
        self.assertTrue(again.compiled and not again.reused)

    def test_a_relative_scratch_is_not_used(self):
        with mock.patch.dict(os.environ, {"HALO_SCRATCH": "halo-scratch"}):
            self.assertEqual(cb.default_scratch(), Path(tempfile.gettempdir()) / "halo-compiled")
        with mock.patch.dict(os.environ, {"HALO_SCRATCH": str(self.tmp)}):
            self.assertEqual(cb.default_scratch(), self.tmp / "halo-compiled")

    def test_scratch_must_be_outside_repo(self):
        with self.assertRaises(ValueError):
            cb.ensure(self.tmp / "repo" / "scratch", "k", good_build, repo=self.tmp / "repo")


if __name__ == "__main__":
    unittest.main()
