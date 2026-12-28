import json
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from math import radians
from multiprocessing import Pipe
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.request import Request, urlopen

from motion.osc_impedance_reference import ImpedanceReference
from motion.osc_impedance import ImpedanceOutput, validate_impedance_position
from scripts.nero_control_server import BackendProcessProxy, ControlRequestHandler
from supervisor.control import OperationalSpaceController
from supervisor.gravity_balance import observe_gravity_balance
from tests.test_osc_impedance import CONFIG, ROOT, Q, Worker


class GravityBalanceTests(unittest.TestCase):
    def test_balance_first_frame_supports_gravity_while_normal_entry_slews(self):
        import json
        saved = json.loads((ROOT / "config/osc_impedance.json").read_text(encoding="utf-8-sig"))
        for balance in (False, True, "hand_guide"):
            output = ImpedanceOutput(ROOT, CONFIG, [-1.] * 7, [1.] * 7,
                                     worker=Worker(), gravity_balance=balance)
            self.addCleanup(output.close)
            frame = output.start(Q)
            if balance:
                self.assertEqual(frame["tau_ff_nm"], frame["gravity_model_tau_nm"])
                self.assertTrue(any(frame["tau_ff_nm"]))
            else:
                self.assertEqual(frame["tau_ff_nm"], [0.] * 7)
            if balance == "hand_guide":
                self.assertEqual(frame["kp"], saved["kp"])
                self.assertEqual(frame["kd"], saved["kd"])

    def test_http_routes_trial_through_public_backend_rpc(self):
        controller = object.__new__(OperationalSpaceController)
        controller._jobs_lock = threading.Lock()
        public, private = Pipe()
        proxy = BackendProcessProxy(SimpleNamespace(is_alive=lambda: True), public, call_timeout_s=2)
        release = threading.Event()
        started = threading.Event()

        def backend():
            while (request := private.recv()) is not None:
                method = getattr(controller, request["method"])
                result = method(*request["args"], **request["kwargs"])
                private.send({"kind": "result", "id": request["id"], "result": result})

        def observe(*args):
            started.set()
            release.wait(2)
            return {"ok": True, "hold_confirmed": True}

        class Handler(ControlRequestHandler):
            runtime = SimpleNamespace(require_broker=lambda: proxy)

        thread = threading.Thread(target=backend, daemon=True)
        thread.start()
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            serving = threading.Thread(target=server.serve_forever, daemon=True)
            serving.start()
            try:
                with patch("supervisor.gravity_balance.observe_gravity_balance", side_effect=observe):
                    url = f"http://127.0.0.1:{server.server_port}/api/diagnostics/gravity-balance"
                    request = Request(url, data=b'{"confirm_supervised":true}',
                                      headers={"Content-Type": "application/json"})
                    with urlopen(request, timeout=2) as response:
                        self.assertEqual(response.status, 202)
                        job = json.load(response)["data"]
                    self.assertTrue(started.wait(1))
                    status_url = f"{url}?trial_id={job['trial_id']}"
                    with urlopen(status_url, timeout=2) as response:
                        self.assertEqual(json.load(response)["data"]["status"], "running")
                    release.set()
                    for _ in range(10):
                        with urlopen(status_url, timeout=2) as response:
                            job = json.load(response)["data"]
                        if job["status"] == "finished":
                            break
                        time.sleep(.02)
                    self.assertTrue(job["result"]["hold_confirmed"])
            finally:
                release.set()
                server.shutdown()
                serving.join(2)
                public.send(None)
                thread.join(2)
                public.close()
                private.close()

    def test_mit_start_reports_joint_outside_limit_without_clamping(self):
        q = [0.] * 6 + [radians(-90.887)]
        lower = [-2.] * 6 + [radians(-89.9544)]
        with self.assertRaisesRegex(ValueError, r"J7 -90.887°.*-89.954°"):
            validate_impedance_position(q, lower, [2.] * 7, label="MIT start position")
        validate_impedance_position([*q[:6], lower[6]], lower, [2.] * 7)

    def test_fixed_hold_stays_anchored_while_measured_position_changes(self):
        ref = ImpedanceReference()
        for index, measured in enumerate((.1, .11, .12), 1):
            candidate = ref.prepare(
                {"feedback_q_rad": [measured] * 7, "reference_action": "hold", "hold_anchor_rad": [.1] * 7,
                 "reference_limits": {"lower_rad": [-1.] * 7, "upper_rad": [1.] * 7}},
                [0.] * 7, started_perf_ns=index * 20_000_000, epoch=1, generation=1,
                max_speed=1., max_acceleration=2.)
            ref.commit(candidate)
            self.assertEqual(candidate["position_rad"], [.1] * 7)
            self.assertEqual(candidate["velocity_rad_s"], [0.] * 7)
        guided = ref.prepare(
            {"feedback_q_rad": [.18] * 7, "reference_action": "hand_guide",
             "reference_limits": {"lower_rad": [-1.] * 7, "upper_rad": [1.] * 7}},
            [0.] * 7, started_perf_ns=80_000_000, epoch=1, generation=1,
            max_speed=1., max_acceleration=2.)
        self.assertEqual(guided["position_rad"], [.18] * 7)
        self.assertEqual(guided["velocity_rad_s"], [0.] * 7)

    def test_signed_drift_uses_gravity_axis_and_limit_returns_to_hold(self):
        anchor = {"feedback_revision": 1, "feedback_monotonic_ns": time.perf_counter_ns(),
                  "measured_tcp_pose": {"position_m": [.1, .1, .015]},
                  "joint_position_rad": [0.] * 7, "joint_velocity_rad_s": [0.] * 7}
        sample = {**anchor, "feedback_revision": 2,
                  "measured_tcp_pose": {"position_m": [.075, .1, .015]}, "mit_command": {"sent_perf_ns": 1}}
        osc = Mock()
        osc.start_session.return_value = {"session": {"id": "balance"}}
        osc.fast_status.side_effect = lambda: {"session": {"id": "balance", "state": "ACTIVE",
                                                          "client_id": osc.start_session.call_args.kwargs["client_id"]}}
        controller = SimpleNamespace(
            _osc=osc, _guard_impedance_settings=Mock(), hold=Mock(return_value={"ok": True}),
            osc_sensor_sample=Mock(return_value=anchor), osc_sensor_samples_after=Mock(return_value=[sample]),
            osc_state=lambda: {"session": {"state": "IDLE"}, "output_mode": "impedance",
                               "workspace": {"min_xyz_m": [-.5, -.5, 0], "max_xyz_m": [.5, .5, .7], "min_tcp_z_m": 0},
                               "impedance": {"gravity_settings": {"base_gravity_direction": [-1, 0, 0],
                                                                   "tool_profile": "agx_gripper"}}})
        with self.assertRaises(PermissionError):
            observe_gravity_balance(controller, {})
        osc.start_session.assert_not_called()
        result = observe_gravity_balance(controller, {"confirm_supervised": True})
        self.assertEqual(result["reason"], "motion_limit_reached")
        self.assertAlmostEqual(result["summary"]["final_upward_displacement_mm"], -25)
        self.assertTrue(result["hold_confirmed"])
        self.assertTrue(osc.start_session.call_args.kwargs["gravity_balance"])
        controller.hold.assert_called_once()
        anchor["feedback_monotonic_ns"] = time.perf_counter_ns()
        controller.osc_sensor_samples_after.return_value = [
            {**sample, "measured_tcp_pose": {"position_m": [.1, .1, -.001]}}
        ]
        result = observe_gravity_balance(controller, {"confirm_supervised": True})
        self.assertEqual(result["reason"], "workspace_boundary_crossed")
        self.assertTrue(result["hold_confirmed"])
