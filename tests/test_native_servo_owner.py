"""Exercise the production SDK dispatch code with an in-memory backend."""
from pathlib import Path
import threading
import time
import unittest

from motion.native_servo_owner import NativeServoOwner
from motion.native_servo_shadow import load_native
from supervisor.authority import ArmWriter, ControlSupervisor, HardwareTxOwner, ServoMode
from supervisor.control import OperationalSpaceController

ROOT = Path(__file__).resolve().parents[1]


class RecordingBackend:
    def __init__(self):
        self.calls = []
        self.partial = False

    def send_cpv_position(self, values):
        self.calls.append(("cpv", threading.get_ident(), list(values)))
        return {"ok": True}

    def send_impedance_command(self, command, execute_guard):
        assert execute_guard()
        self.calls.append(("mit", threading.get_ident(), command))
        if self.partial:
            error = PermissionError("simulated partial batch")
            error.partial_batch = True
            raise error
        return {"ok": True}


class NativeOwnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (ROOT / "runtime/native_servo/_nero_native_servo.pyd").exists():
            raise unittest.SkipTest("native extension not built")
        cls.n = load_native(ROOT)

    def setUp(self):
        self.backend = RecordingBackend()
        self.owner = HardwareTxOwner(self.backend)
        self.addCleanup(self.owner.close)
        self.owner.advance_epoch(1)
        self.limits = self.n.Limits()
        for field, value in {"lower": -2, "upper": 2, "speed": 1, "acceleration": 10,
                             "margin": .02, "torque": 2, "slew": 10}.items():
            setattr(self.limits, field, [value] * 7)
        self.servo = self.n.Servo(100, self.limits)
        self.servo.start()
        self.addCleanup(self.servo.close)

    def context(self, generation):
        return {"gate_ok": True, "target_generation": generation, "max_joint_speed_rad_s": 1,
                "max_joint_acceleration_rad_s2": 10,
                "impedance_command": {"kp": [1.] * 7, "kd": [.2] * 7, "reference_action": "track",
                                      "reference_limits": {"lower_rad": [-2.] * 7, "upper_rad": [2.] * 7},
                                      "feedback_q_rad": [0.] * 7, "feedback_velocity_rad_s": [0.] * 7}}

    def begin(self, mode, authorized=lambda: True):
        self.assertTrue(self.servo.arm(1, mode))
        link = NativeServoOwner(self.n, self.servo, self.owner, self.limits, 1, mode, authorized)
        self.assertTrue(link.feedback(q=[0.] * 7, dq=[0.] * 7, torque=[0.] * 7,
                                      received_monotonic_ns=time.monotonic_ns()))
        t = self.n.Target()
        t.q, t.dq = [0.] * 7, [.05] * 7
        t.epoch, t.generation, t.stamp_ns = 1, 5, self.n.now_ns()
        self.assertTrue(self.servo.target(t))
        g = self.n.Gravity()
        g.model_q, g.tau = [0.] * 7, [.2] * 7
        g.epoch, g.stamp_ns = 1, self.n.now_ns()
        self.assertTrue(self.servo.gravity(g))
        return link

    def test_mit_uses_existing_tx_thread_with_position_and_velocity(self):
        mode = self.n.Mode.Mit
        link = self.begin(mode)
        first = link.relay_once(self.context, 100)
        second = link.relay_once(self.context, 100)
        self.assertEqual(first["status"], "sent")
        self.assertEqual(second["status"], "sent")
        method, thread_id, command = self.backend.calls[-1]
        self.assertEqual(method, "mit")
        self.assertEqual(thread_id, self.owner._thread.ident)
        self.assertGreater(command["q_des_rad"][0], 0)
        self.assertGreater(command["dq_des_rad_s"][0], 0)
        self.assertGreater(command["tau_ff_nm"][0], 0)
        self.assertEqual(second["mit_capture"]["q_des_rad"], command["q_des_rad"])
        self.assertEqual(self.servo.status().acknowledged, 2)

    def test_existing_sdk_space_gravity_is_preserved_on_first_mit_reference(self):
        link = self.begin(self.n.Mode.Mit)
        self.assertTrue(link.gravity(model_q=[0.] * 7, torque_sdk=[.37] * 7,
                                     computed_monotonic_ns=time.monotonic_ns()))
        first = link.relay_once(self.context, 100)
        self.assertEqual(first["status"], "sent")
        self.assertEqual(self.backend.calls[-1][2]["tau_ff_nm"], [.37] * 7)
        self.assertEqual(self.backend.calls[-1][2]["dq_des_rad_s"], [0.] * 7)

    def test_cpv_end_to_end(self):
        link = self.begin(self.n.Mode.Cpv)
        self.assertEqual(link.relay_once(self.context, 100)["status"], "sent")
        second = link.relay_once(self.context, 100)
        self.assertEqual(second["status"], "sent")
        self.assertEqual(self.backend.calls[-1], ("cpv", self.owner._thread.ident, second["joint_target_rad"]))
        self.assertGreater(second["joint_target_rad"][0], 0)

    def test_authority_loss_prevents_submission(self):
        link = self.begin(self.n.Mode.Cpv)
        self.owner.advance_epoch(2)
        self.assertEqual(link.relay_once(self.context, 100)["status"], "revoked")
        self.assertEqual(self.backend.calls, [])

    def test_expiration_between_take_and_python_sdk(self):
        link = self.begin(self.n.Mode.Cpv)
        def delayed(generation):
            time.sleep(.04)
            return self.context(generation)
        self.assertEqual(link.relay_once(delayed, 100)["status"], "revoked")
        self.assertEqual(self.backend.calls, [])

    def test_partial_mit_latches_native_and_owner_fault(self):
        self.backend.partial = True
        link = self.begin(self.n.Mode.Mit)
        self.assertEqual(link.relay_once(self.context, 100)["status"], "failed")
        self.assertEqual(self.servo.status().reason, self.n.Reason.TransportFailed)
        self.assertIsNone(link.relay_once(self.context, 5))
        self.assertEqual(len(self.backend.calls), 1)

    def test_final_braking_reference_needs_transport_and_hold_confirmation(self):
        link = self.begin(self.n.Mode.Cpv)
        self.assertEqual(link.relay_once(self.context, 100)["status"], "sent")
        self.assertTrue(self.servo.brake(1))
        self.assertFalse(self.servo.hold_confirmed(1))
        self.assertEqual(link.relay_once(self.context, 100)["status"], "sent")
        self.assertEqual(self.servo.status().state, self.n.State.AwaitHold)
        self.assertFalse(self.servo.hold_confirmed(2))
        self.assertTrue(self.servo.hold_confirmed(1))
        self.assertEqual(self.servo.status().state, self.n.State.HoldReady)

    def test_production_controller_routes_then_fences_native_tracking(self):
        controller = OperationalSpaceController.__new__(OperationalSpaceController)
        controller._transport_owner = self.owner
        controller._native_tracking = None
        controller._native_tracking_lock = threading.RLock()
        controller.supervisor = ControlSupervisor()
        controller.supervisor.transition(ArmWriter.SERVO, ServoMode.TRACKING, "test", advance_epoch=True)
        self.addCleanup(controller._stop_native_tracking)
        entry = {**self.context(5), "joint_target_rad": [0.] * 7, "joint_velocity_rad_s": [.05] * 7,
                 "cpv_reference": {"reference_id": "track-1", "lower_rad": [-2.] * 7, "upper_rad": [2.] * 7},
                 "published_perf_ns": time.perf_counter_ns(),
                 "native_sample": {"hz": 100, "q": [0.] * 7, "dq": [0.] * 7, "tau": [0.] * 7,
                                   "received_ns": time.monotonic_ns(), "speed": [1.] * 7,
                                   "acceleration": [10.] * 7, "margin": [.02] * 7}}
        result = controller.publish_servo_position(entry, "session", 1)
        self.assertEqual(result["status"], "native_pending")
        deadline = time.perf_counter() + .25
        while not self.backend.calls and time.perf_counter() < deadline:
            time.sleep(.001)
        self.assertTrue(self.backend.calls)
        self.assertEqual(self.backend.calls[0][0], "cpv")
        controller._stop_native_tracking(1)
        before = len(self.backend.calls)
        time.sleep(.04)
        self.assertEqual(len(self.backend.calls), before)
        self.assertEqual(self.owner.cpv_diagnostics()["cpv_reference"]["reference_id"], "track-1")
