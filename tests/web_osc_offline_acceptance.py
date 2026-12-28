"""Exercise the web HTTP and OSC fast mailbox path without loading a CAN driver."""
from __future__ import annotations

import argparse
from bisect import bisect_left
import json
from multiprocessing import Pipe
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
from urllib.request import Request, urlopen

from nero_console.application.adapter_runtime import OscClient
from nero_console.application.web_input_adapter import WebInputAdapter
from scripts.nero_control_server import (
    BackendProcessProxy, ControlRequestHandler, ExclusiveThreadingHTTPServer,
    _backend_fast_requests,
)
from supervisor.control import OperationalSpaceController
from supervisor.osc_input_journal import OscInputJournal
from tests.test_osc_runtime import FakeBroker, FakeSolver, OscController


class OfflineController(OperationalSpaceController):
    def __init__(self, path: Path, pink: bool) -> None:
        self.fake = FakeBroker()
        config_path = Path(__file__).resolve().parents[1] / "config" / "osc.json"
        config = json.loads(config_path.read_text(encoding="utf-8-sig"))
        for key in ("urdf", "script", "python"):
            config["solver"][key] = str(config_path.parent.parent / config["solver"][key])
        if not pink:
            config["shadow_initial_joints_rad"] = [0.0] * 7
        self._osc = OscController(self.fake, path, config)
        if not pink:
            self._osc.solver = FakeSolver()
        self._osc_inputs = OscInputJournal()

    def osc_start(self, client_id, execution_mode, input_source):
        assert execution_mode == "shadow"
        return super().osc_start(client_id, execution_mode, input_source)

    def osc_track_tcp_nonblocking(self, *args, **kwargs):
        # Admission latency must not subtract distance from a velocity intent.
        time.sleep(.004)
        return super().osc_track_tcp_nonblocking(*args, **kwargs)

    def osc_state(self):
        return self._osc.status()


def wait_for(predicate, timeout=2.0):
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if predicate():
            return
        time.sleep(0.004)
    raise AssertionError("condition not met before timeout")


def frequency(rows):
    stamps = [row["accepted_perf_ns"] for row in rows]
    gaps = sorted((b - a) / 1e6 for a, b in zip(stamps, stamps[1:]))
    window = 1_000_000_000
    # Counts can decrease only just after a receipt leaves the sliding window.
    starts = [stamps[0], *(stamp + 1 for stamp in stamps if stamp + 1 + window <= stamps[-1])]
    return {
        "targets": len(stamps),
        "rate_hz": round((len(stamps) - 1) * 1e9 / (stamps[-1] - stamps[0]), 3),
        "min_per_second": min(bisect_left(stamps, start + window) - bisect_left(stamps, start)
                              for start in starts),
        "p95_ms": round(gaps[int(0.95 * (len(gaps) - 1))], 3),
        "p99_ms": round(gaps[int(0.99 * (len(gaps) - 1))], 3),
        "max_ms": round(gaps[-1], 3),
        "over_40_ms": sum(gap > 40 for gap in gaps),
    }


def run(path, pink=False):
    controller = OfflineController(path, pink)
    stop = threading.Event()
    general, general_peer = Pipe()
    fast, fast_peer = Pipe()
    for connection, allowed in ((general_peer, {"osc_start", "osc_state", "osc_stop", "osc_web_hold", "osc_web_anchor", "osc_heartbeat"}),
                                (fast_peer, None)):
        threading.Thread(target=_backend_fast_requests, args=(connection, controller, stop, allowed),
                         daemon=True).start()
    proxy = BackendProcessProxy(SimpleNamespace(is_alive=lambda: True), general, call_timeout_s=15,
                                fast_connection=fast)
    rows = []
    web = WebInputAdapter(OscClient(proxy, "web"), SimpleNamespace(append=rows.append))

    class Handler(ControlRequestHandler):
        runtime = SimpleNamespace(require_broker=lambda: proxy,
                                  require_adapters=lambda: SimpleNamespace(web=web))

        def log_message(self, *_):
            pass

    server = ExclusiveThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    poll_stop = threading.Event()
    poll_errors = []
    consumed_sequences = []
    simulated_solver_samples = []
    read_counts = []

    def request(endpoint, body=None):
        url = f"http://127.0.0.1:{server.server_port}/api/{endpoint}"
        data = json.dumps(body).encode() if body is not None else None
        with urlopen(Request(url, data, {"Content-Type": "application/json"}), timeout=15) as response:
            return json.load(response)["data"]

    def poll():
        deadline = time.perf_counter()
        while not poll_stop.is_set():
            try:
                snapshot = request("osc/state")
                consumed_sequences.append(snapshot["session"]["sequence"])
                simulated_solver_samples.append(snapshot.get("execution_sample") or {})
                read_counts.append(1)
            except Exception as exc:
                poll_errors.append(str(exc))
                return
            deadline += 0.020
            poll_stop.wait(max(0, deadline - time.perf_counter()))

    def accepted(gesture):
        return [row for row in rows if row.get("gesture") == gesture and row.get("accepted")]

    def hold_seen(reason):
        return any(row["event"] == "hold" and reason in row["reason"] and row["accepted"] for row in rows)

    try:
        started = request("osc/session/start", {"client_id": "offline", "execution_mode": "shadow",
                                              "input_source": "web"})
        owner = {"session_id": started["session"]["id"], "client_id": "offline",
                 "binding": started["web_binding"]}
        threading.Thread(target=poll, daemon=True).start()

        def intent(sequence, gesture, active=True):
            axes = [0, (0.06 if pink else 0.2) if active else 0, 0, 0, 0, 0]
            return request("adapters/web/intent", {**owner, "sequence": sequence,
                                                   "gesture": gesture, "axes": axes, "scale": 0.5})

        sequence = 0
        end = time.perf_counter() + 5
        while time.perf_counter() < end:
            sequence += 1
            if sequence % 12 == 0:
                request("osc/session/heartbeat", owner)
            assert intent(sequence, 1)["ok"], rows[-5:]
            time.sleep((0.047, 0.065, 0.089)[sequence % 3])
        assert intent(sequence + 2, 1, False)["ok"]
        assert intent(sequence + 1, 1)["superseded"]
        assert not intent(sequence + 3, 1)["ok"]
        for offset in range(4, 13):
            assert intent(sequence + offset, 1, False)["ok"]
            time.sleep(.04)
        sequence += 9
        neutral = [row for row in accepted(1) if row.get("neutral")]
        assert len(neutral) >= 10 and all(row["target_pose"] == neutral[0]["target_pose"] for row in neutral)
        assert not hold_seen("released"), rows[-8:]
        assert request("osc/state")["diagnostics"]["trajectory_state"] == "RUNNING"
        moving = [row for row in accepted(1) if not row.get("neutral")]
        stats = frequency(moving)
        assert stats["min_per_second"] >= 50 and stats["over_40_ms"] == 0, stats
        assert len(moving) >= 250, stats
        consumed = len(set(consumed_sequences) & {row["sequence"] for row in moving})
        assert consumed >= 180, consumed
        filtered = [sample for sample in simulated_solver_samples
                    if sample.get("cpv_translation_smoothing_active")]
        assert filtered, "web target never reached the CPV translation filter"
        for sample in filtered:
            assert sample["solver_target_tcp"]["orientation_xyzw"] == sample["target_tcp"]["orientation_xyzw"]
        max_filter_lag = max(sample["target_tcp"]["position_m"][1]
                             - sample["solver_target_tcp"]["position_m"][1] for sample in filtered)
        assert max_filter_lag > .0001, max_filter_lag
        y = [row["target_pose"]["position_m"][1] for row in moving]
        assert all(b > a for a, b in zip(y, y[1:]))
        motion_time = (moving[-1]["submit_perf_ns"] - moving[0]["submit_perf_ns"]) / 1e9
        expected_y = (0.009 if pink else 0.030) * motion_time
        assert abs(y[-1] - y[0] - expected_y) < .001, (y[-1] - y[0], expected_y)
        x = moving[0]["target_pose"]["position_m"][0]
        assert all(row["target_pose"]["position_m"][0] == x for row in moving)
        assert all(event["accepted"] for event in controller._osc_inputs.read(0)["events"]
                   if event["command"]["type"] == "track_tcp")

        assert intent(sequence + 4, 2)["ok"]
        try:
            wait_for(lambda: len(accepted(2)) >= 3)
        except AssertionError as exc:
            raise AssertionError((rows[-5:], controller.osc_fast_state())) from exc
        wait_for(lambda: hold_seen("timed out"))
        timeout_ms = (next(row["perf_ns"] for row in rows if row["event"] == "hold" and
                           "intent timed out" in row["reason"]) -
                      accepted(2)[-1]["intent_perf_ns"]) / 1e6
        assert not intent(sequence + 5, 2)["ok"]
        wait_for(lambda: request("osc/state")["diagnostics"]["trajectory_state"] == "HOLD_READY")

        assert intent(sequence + 6, 3)["ok"]
        wait_for(lambda: len(accepted(3)) >= 2)
        with web.lock:
            time.sleep(0.065)
        wait_for(lambda: hold_seen("period exceeded"))
        assert not intent(sequence + 7, 3)["ok"]

        assert intent(sequence + 8, 4)["ok"]
        wait_for(lambda: len(accepted(4)) >= 2)
        # This is the same session-scoped stop POST used by pagehide/blur.
        assert request("osc/session/stop", {**owner, "binding": "expired", "reason": "stale exit"})["superseded"]
        assert request("osc/session/stop", {**owner, "reason": "offline page hidden"})["ok"]
        assert request("osc/state")["session"]["state"] != "ACTIVE"
        assert not poll_errors, poll_errors
        assert not controller.fake.robot.positions
        return {**stats, "solver": "Pink" if pink else "fake",
                "input_posts": sequence, "state_polls": len(read_counts),
                "distinct_consumed_sequences_observed": consumed,
                "max_cpv_filter_lag_mm": round(max_filter_lag * 1000, 3),
                "timeout_hold_ms": round(timeout_ms, 3), "release_and_stale_packets": "pass",
                "scheduler_stall": "pass", "page_exit_stop": "pass",
                "y_displacement_mm": round((y[-1] - y[0]) * 1000, 3),
                "actuator_batches": len(controller.fake.robot.positions)}
    finally:
        poll_stop.set()
        web.close()
        controller._osc.stop_event.set()
        if controller._osc.thread:
            controller._osc.thread.join(1)
        controller._osc._test_rx_receiver.close()
        controller._osc.pico_trace_logger.close()
        controller._osc.solver.close()
        server.shutdown()
        server.server_close()
        stop.set()
        general.close()
        fast.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pink", action="store_true", help="use the installed Pink solver")
    with TemporaryDirectory() as temp:
        print(json.dumps(run(Path(temp), parser.parse_args().pink), indent=2))
