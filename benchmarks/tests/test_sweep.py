# SPDX-FileCopyrightText: Copyright (c) 2026 Ankit Gala
# SPDX-License-Identifier: Apache-2.0
"""sweep.py running its points, with bench.py stubbed out at runner.launch. No torch, GPU or Linux needed.

    python3 -m unittest discover -s benchmarks/tests
"""
import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sweep  # noqa: E402
from benchmark import ENTRY, runner  # noqa: E402
from benchmark import sweep as point  # noqa: E402

QD = "RUNAI_STREAMER_FS_QUEUE_DEPTH"
STRATEGY = "RUNAI_STREAMER_FS_STRATEGY"


def results(ok=True, gibps=11.83, runs=None):
    return {"schema": 3, "settings": {"repeats": 3}, "results": [
        {"test": "streamer_cpu", "ok": ok, "gibps": gibps, "runs": runs or [{"load_s": 0.2, "gibps": gibps}]}]}


def bench(code=0, written=None, stdout="", stderr="", killed=None):
    """A runner.launch stand-in for one bench.py run: writes the results file it is given, if any."""
    def launch(cmd, env, timeout, grace=0):
        if written is not None:
            with open(cmd[cmd.index("--out") + 1], "w") as f:
                json.dump(written, f)
        return stdout, stderr, killed, code
    return launch


def option_values(cmd, option):
    return [cmd[i + 1] for i, arg in enumerate(cmd) if arg == option]


class SweepTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.out_dir = os.path.join(self.dir.name, "sweep")

    def run_point(self, launch, settings=None, **over):
        args = dict(model_dir="/models/m", settings=settings or {QD: "64,nfs=32"}, test="streamer_cpu",
                    out=os.path.join(self.dir.name, "p.json"), log_dir=os.path.join(self.dir.name, "logs"),
                    timeout=60)
        args.update(over)
        self.calls = []

        def record(cmd, env, timeout, grace=0):
            self.calls.append((cmd, timeout, grace))
            return launch(cmd, env, timeout)

        with mock.patch.object(runner, "launch", record):
            status, detail = point.run_point(**args)
        with open(args["out"]) as f:
            return status, detail, json.load(f)

    def sweep(self, launches, *args):
        """sweep.py over two points, each bench.py run answered by the next of launches."""
        todo = iter(launches)
        self.calls = []

        def fake(cmd, env, timeout, grace=0):
            self.calls.append(cmd)
            return next(todo)(cmd, env, timeout)

        out = io.StringIO()
        code = 0
        with mock.patch.object(runner, "launch", fake), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(io.StringIO()):
            try:
                sweep.main(["/models/m", "--tests", "streamer_cpu", "--out-dir", self.out_dir,
                            "--vary", f"{QD}=16", "--vary", f"{QD}=64,nfs=32"] + list(args))
            except SystemExit as e:
                code = e.code
        return code, out.getvalue().splitlines()

    def test_command_line(self):
        self.run_point(bench(written=results()), settings={STRATEGY: "io_uring_buffered", QD: "64,nfs=32"},
                       timeout=90)
        (cmd, timeout, grace), = self.calls
        self.assertEqual(cmd[:3], [sys.executable, ENTRY, "/models/m"])
        self.assertEqual(option_values(cmd, "--env"), [f"{STRATEGY}=io_uring_buffered", f"{QD}=64,nfs=32"])
        self.assertEqual(option_values(cmd, "--tests"), ["streamer_cpu"])
        self.assertEqual(option_values(cmd, "--out"), [os.path.join(self.dir.name, "p.json")])
        self.assertEqual(option_values(cmd, "--log-dir"), [os.path.join(self.dir.name, "logs")])
        self.assertIn("--no-calibrate", cmd)
        self.assertNotIn("--profile", cmd)
        self.assertEqual((timeout, grace), (90, point.GRACE_S))

    def test_a_profile_is_passed_and_calibration_is_left_to_bench(self):
        self.run_point(bench(written=results()), profile="machine_profile.json")
        cmd = self.calls[0][0]
        self.assertEqual(option_values(cmd, "--profile"), ["machine_profile.json"])
        self.assertNotIn("--no-calibrate", cmd)

    def test_ok(self):
        status, detail, data = self.run_point(bench(written=results()))
        self.assertEqual((status, detail), (point.OK, "11.83 GiB/s"))
        self.assertEqual(data, results())

    def test_ran_and_failed_keeps_the_results_file(self):
        failed = results(ok=False, runs=[{"failed": "Traceback\nValueError: unknown FS_STRATEGY bogus"}])
        status, detail, data = self.run_point(bench(code=1, written=failed))
        self.assertEqual((status, detail), (point.FAILED, "ValueError: unknown FS_STRATEGY bogus"))
        self.assertEqual(data, failed)

    def test_wrong_data_fails(self):
        invalid = results(ok=False, runs=[{"load_s": 0.2, "gibps": 11.0, "errors": ["w: data differs"]}])
        status, detail, _ = self.run_point(bench(code=1, written=invalid))
        self.assertEqual((status, detail), (point.FAILED, "w: data differs"))

    def test_a_nonzero_exit_fails_even_with_ok_results(self):
        status, detail, _ = self.run_point(bench(code=1, written=results(), stderr="OSError: disk full\n"))
        self.assertEqual((status, detail), (point.FAILED, "OSError: disk full"))

    def test_crashed_before_measuring_writes_a_failure_file(self):
        status, detail, data = self.run_point(bench(code=1, stderr="--env NOEQUALS: expected K=V\n"))
        self.assertEqual((status, detail), (point.CRASHED, "--env NOEQUALS: expected K=V"))
        self.assertEqual(data, {"failure": "--env NOEQUALS: expected K=V\n", "status": "crashed",
                                "settings": {"env": {QD: "64,nfs=32"}}})

    def test_a_crash_without_output_names_the_exit_status(self):
        status, detail, data = self.run_point(bench(code=-11))
        self.assertEqual((status, detail), (point.CRASHED, "bench.py exited with status -11"))
        self.assertEqual(data["failure"], "bench.py exited with status -11")

    def test_an_unreadable_results_file_is_a_crash(self):
        status, _, data = self.run_point(bench(code=0, written="not results"))
        self.assertEqual(status, point.CRASHED)
        self.assertIn("failure", data)

    def test_a_results_file_from_an_earlier_run_is_not_taken(self):
        out = os.path.join(self.dir.name, "p.json")
        with open(out, "w") as f:
            json.dump(results(), f)
        status, _, data = self.run_point(bench(code=1, stderr="boom"))
        self.assertEqual(status, point.CRASHED)
        self.assertEqual(data["failure"], "boom")

    def test_skipped(self):
        status, detail, data = self.run_point(bench(code=3, stderr="nothing to run: the model is 80 GiB\n"))
        self.assertEqual((status, detail), (point.SKIP, "nothing to run: the model is 80 GiB"))
        self.assertEqual(data["status"], "skipped")

    def test_timed_out(self):
        # bench.py may have written its file before the kill; a point that was killed is not ok.
        status, detail, data = self.run_point(bench(code=-9, written=results(), killed="timed out after 60 s"))
        self.assertEqual((status, detail), (point.TIMED_OUT, "timed out after 60 s"))
        self.assertEqual(data["failure"], "timed out after 60 s")

    @unittest.skipUnless(hasattr(os, "killpg"), "needs process groups")
    def test_launch_gives_the_exit_status_and_kills_on_timeout(self):
        out, err, killed, code = runner.launch([sys.executable, "-c", "import sys; print('x'); sys.exit(3)"],
                                               None, 60)
        self.assertEqual((out, killed, code), ("x\n", None, 3))
        _, _, killed, code = runner.launch([sys.executable, "-c", "import time; time.sleep(60)"], None, 1)
        self.assertEqual(killed, "timed out after 1 s")
        self.assertNotEqual(code, 0)

    @unittest.skipUnless(hasattr(os, "killpg"), "needs process groups")
    def test_a_timed_out_point_takes_the_measured_process_with_it(self):
        self.check_measured_process_is_killed()

    @unittest.skipUnless(hasattr(os, "killpg"), "needs process groups")
    def test_a_sweep_that_ignores_sigint_still_takes_the_measured_process(self):
        previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            self.check_measured_process_is_killed()
        finally:
            signal.signal(signal.SIGINT, previous)

    def check_measured_process_is_killed(self):
        # bench.py starts its measured process in a session of its own, out of reach of a kill of its group.
        pid_file = os.path.join(self.dir.name, "pid")
        measured = f"import os, time; open({pid_file!r}, 'w').write(str(os.getpid())); time.sleep(60)"
        bench_py = (f"import sys; sys.path.insert(0, {os.path.dirname(ENTRY)!r}); from benchmark import runner; "
                    f"runner.launch([sys.executable, '-c', {measured!r}], None, 60)")
        _, _, killed, _ = runner.launch([sys.executable, "-c", bench_py], None, 3, point.GRACE_S)
        self.assertEqual(killed, "timed out after 3 s")
        with open(pid_file) as f:
            pid = int(f.read())
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    @unittest.skipUnless(hasattr(os, "killpg"), "needs process groups")
    def test_a_second_ctrl_c_still_waits_for_bench_to_stop_the_measured_process(self):
        self.check_second_ctrl_c()

    @unittest.skipUnless(hasattr(os, "killpg"), "needs process groups")
    def test_a_second_ctrl_c_outside_the_wait_still_waits(self):
        poll = subprocess.Popen.poll
        raised = []

        def interrupted_poll(p):
            if not raised:
                raised.append(True)
                raise KeyboardInterrupt
            return poll(p)

        with mock.patch.object(subprocess.Popen, "poll", interrupted_poll):
            self.check_second_ctrl_c()
        self.assertTrue(raised)

    def check_second_ctrl_c(self):
        pid_file = os.path.join(self.dir.name, "pid")
        measured = f"import os, time; open({pid_file!r}, 'w').write(str(os.getpid())); time.sleep(60)"
        # A bench.py that presses Ctrl-C on the sweep again, then takes a second to stop its measured process.
        slow_bench = ("import os, signal, subprocess, sys, time\n"
                      f"m = subprocess.Popen([sys.executable, '-c', {measured!r}], start_new_session=True)\n"
                      "def stop(*_):\n"
                      "    os.kill(os.getppid(), signal.SIGINT)\n"
                      "    time.sleep(1)\n"
                      "    os.killpg(m.pid, signal.SIGKILL)\n"
                      "    m.wait()\n"
                      "    sys.exit(1)\n"
                      "signal.signal(signal.SIGINT, stop)\n"
                      "time.sleep(60)\n")
        with self.assertRaises(KeyboardInterrupt):
            runner.launch([sys.executable, "-c", slow_bench], None, 3, point.GRACE_S)
        with open(pid_file) as f:
            pid = int(f.read())
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_exit_status(self):
        self.assertEqual(point.exit_status([point.OK, point.OK]), 0)
        self.assertEqual(point.exit_status([point.SKIP, point.SKIP]), 3)
        for statuses in ([point.OK, point.FAILED], [point.OK, point.SKIP], [point.TIMED_OUT],
                         [point.CRASHED, point.SKIP]):
            with self.subTest(statuses):
                self.assertEqual(point.exit_status(statuses), 1)

    def test_sweep_runs_every_point_and_prints_a_line_each(self):
        code, lines = self.sweep([bench(written=results()), bench(code=1, stderr="boom\n")])
        self.assertEqual(code, 1)
        self.assertEqual(lines, ["2 points", f"1  {QD}=16  OK: 11.83 GiB/s", f"2  {QD}=64,nfs=32  CRASHED: boom"])
        self.assertEqual(sorted(os.listdir(self.out_dir)), ["point-1.json", "point-2.json"])
        self.assertEqual([option_values(cmd, "--log-dir") for cmd in self.calls],
                         [[os.path.join(self.out_dir, "logs", "point-1")],
                          [os.path.join(self.out_dir, "logs", "point-2")]])

    def test_sweep_exit_status(self):
        skipped = bench(code=3, stderr="nothing to run\n")
        for n, (launches, expected) in enumerate((([bench(written=results())] * 2, 0), ([skipped] * 2, 3),
                                                  ([bench(written=results()), bench(killed="timed out", code=-9)], 1))):
            with self.subTest(expected):
                self.out_dir = os.path.join(self.dir.name, str(n))
                self.assertEqual(self.sweep(launches)[0], expected)

    def test_sweep_errors_exit_2(self):
        used = os.path.join(self.dir.name, "used")
        os.makedirs(used)
        with open(os.path.join(used, "point-1.json"), "w") as f:
            f.write("{}")
        new = ["/models/m", "--vary", f"{QD}=16", "--out-dir", self.out_dir]
        cases = {"no --tests": new, "a distributed test": new + ["--tests", "streamer_dist"],
                 "an unknown test": new + ["--tests", "nope"],
                 "a timeout below 1": new + ["--tests", "streamer_cpu", "--timeout", "0"],
                 "a missing --profile": new + ["--tests", "streamer_cpu", "--profile", os.path.join(used, "no")],
                 "a used --out-dir": ["/models/m", "--vary", f"{QD}=16", "--out-dir", used, "--tests", "streamer_cpu"]}
        for name, argv in cases.items():
            with self.subTest(name):
                err = io.StringIO()
                with mock.patch.object(runner, "launch") as launch, contextlib.redirect_stderr(err), \
                        self.assertRaises(SystemExit) as e:
                    sweep.main(argv)
                self.assertEqual(e.exception.code, 2)
                self.assertIn("error:", err.getvalue())
                launch.assert_not_called()
        self.assertFalse(os.path.exists(self.out_dir))

if __name__ == "__main__":
    unittest.main()
