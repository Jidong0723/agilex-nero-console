from __future__ import annotations

import json
import tempfile
import time
import unittest
from itertools import chain, count
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from motion.osc import KinematicsClient, OscRuntime, _OperationalSpaceServo


ROOT = Path(__file__).resolve().parents[1]
POSE = {"position_m": [0.1, 0.2, 0.3], "orientation_xyzw": [0.0, 0.0, 0.0, 1.0]}


class SolverDeadlineTests(unittest.TestCase):
    def test_matching_reply_must_be_ready_within_the_high_resolution_budget(self):
        client = KinematicsClient(ROOT, {})
        sample = {"control_sample_id": 1, "motion_epoch": 2, "target_generation": 3}
        for elapsed_ns in (4_900_000, 5_100_000):
            with self.subTest(elapsed_ns=elapsed_ns):
                def submit(request):
                    client._latest_motion_response = {
                        **sample,
                        "osc_pink_response_ready_perf_ns": request["osc_pink_requested_perf_ns"] + elapsed_ns,
                    }

                with patch.object(client, "submit", side_effect=submit):
                    response = client.solve_current(sample, .005)
                self.assertEqual(response is not None, elapsed_ns < 5_000_000)
                self.assertIsNone(client._latest_motion_response)


class DirectCpvTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.config = json.loads((ROOT / "config/osc.json").read_text(encoding="utf-8"))
        # The numeric assertions below use a 20 ms integration step.
        self.config["runtime"]["control_hz"] = 50
        self.config["solver"]["dt_s"] = .02
        self.config["solver"]["urdf"] = str(ROOT / "vendor/nero_description/nero_description.urdf")
        self.config["solver"]["joint_acceleration_limit_rad_s2"] = 2.0
        self.config["state_estimator"]["enabled"] = False
        self.config["shadow_transport"]["enabled"] = False
        self.q = [0.1] * 7
        self.feedback_age = 0.0
        self.raw_velocity = [0.5] * 7
        self.fresh_solver = True
        self.hardware = Mock()
        self.hardware.servo_can_write.return_value = True
        self.hardware.servo_transport_diagnostics.return_value = {}
        self.hardware.publish_servo_position.return_value = {"mailbox_revision": 1}
        self.hardware.wait_for_servo_result.return_value = {"status": "sent"}
        with patch("supervisor.logging.AsyncJsonlTraceLogger"), patch.object(
            _OperationalSpaceServo, "_enable_high_resolution_timer"
        ):
            self.servo = _OperationalSpaceServo(
                self.hardware, Path(folder.name), self.config, Mock()
            )
        self.servo.solver = SimpleNamespace(solve_current=self.solve_current)
        authority = {
            "effective_lower_rad": [-1.0] * 7,
            "effective_upper_rad": [1.0] * 7,
            "controller_speed_rad_s": [1.0] * 7,
            "controller_acceleration_rad_s2": [2.0] * 7,
        }
        self.servo.supervisor.configure(authority, [1.0] * 7, [2.0] * 7)
        self.servo._initialize_trajectory(self.q)
        self.servo.shadow_joints = list(self.q)
        self.servo.session = {
            "state": "ACTIVE", "session_id": "test", "execution_mode": "hardware", "sequence": 1,
        }
        self.servo.command = {
            "sequence": 1, "host_monotonic_ns": time.monotonic_ns(),
            "target_pose": dict(POSE), "target_generation": 1,
        }
        self.servo.trajectory_state = "RUNNING"
        self.servo._feedback_snapshot = self.feedback
        # Stop after one complete cycle without depending on scheduler timing.
        set_result = self.servo._set_result

        def stop_after_result(*args, **kwargs):
            set_result(*args, **kwargs)
            self.servo.stop_event.set()

        self.servo._set_result = stop_after_result

    def feedback(self):
        return {
            "joints": list(self.q), "velocities": [0.0] * 7,
            "monotonic_ns": time.monotonic_ns() - int(self.feedback_age * 1e9),
        }

    def solve_current(self, request, timeout):
        if not self.fresh_solver:
            return None
        return {
            "ok": True, "pink_joint_velocity_rad_s": list(self.raw_velocity),
            "joint_state_monotonic_ns": request["joint_state_monotonic_ns"],
            "tcp": dict(POSE), "measured_tcp": dict(POSE),
            "target_generation": request["target_generation"],
            "position_error_m": 0.1, "orientation_error_rad": 0.1,
        }

    def step(self):
        self.servo.stop_event.clear()
        self.servo._loop()
        self.assertEqual(len(self.servo._cycle_trace), self.servo.output_count)
        return self.servo.last_output

    def test_scheduler_skips_overdue_slots_and_keeps_original_phase(self):
        self.config["runtime"]["control_hz"] = 100
        origin = 1_000_000_000
        clock = chain((origin, origin + 23_000_000, origin + 30_000_000),
                      count(origin + 30_001_000, 1000))
        with patch("motion.osc.time.perf_counter_ns", side_effect=clock), \
                patch("motion.osc.time.sleep") as sleep:
            self.step()
        sleep.assert_not_called()
        timing = self.servo.pico_trace_logger.append.call_args.args[0]
        self.assertEqual(timing["schedule_slot"], 3)
        self.assertEqual(timing["skipped_slots_total"], 3)
        self.assertEqual(timing["marks_ns"]["tick"], origin + 30_000_000)
        self.hardware.publish_servo_position.assert_called_once()

    def test_hardware_integrates_acceleration_limited_velocity_once(self):
        result = self.step()
        self.assertTrue(self.servo.last_result["ok"], self.servo.last_result)
        for q, velocity in zip(result["final_joint_target_rad"], result["final_joint_velocity_rad_s"]):
            self.assertAlmostEqual(velocity, 0.04)
            self.assertAlmostEqual(q, 0.1008)
        published = self.hardware.publish_servo_position.call_args.args[0]
        self.assertEqual(published["joint_target_rad"], result["final_joint_target_rad"])
        self.assertEqual(published["max_joint_acceleration_rad_s2"], 2.0)

    def test_hold_anchor_requires_fresh_feedback_and_matching_epoch(self):
        self.servo.session["client_id"] = "pico"
        self.servo.trajectory_state = "HOLD_READY"
        self.servo._feedback_snapshot = lambda: {"joints": self.q, "age_s": 0,
                                               "monotonic_ns": time.monotonic_ns()}
        self.servo._current_tcp_pose = Mock(return_value=POSE)
        self.assertEqual(self.servo.web_anchor("test", "pico"), POSE)
        self.servo._feedback_snapshot = lambda: {"joints": self.q, "age_s": .2,
                                               "monotonic_ns": time.monotonic_ns()}
        self.assertIsNone(self.servo.web_anchor("test", "pico"))
        self.servo._feedback_snapshot = lambda: {"joints": self.q, "age_s": 0,
                                               "monotonic_ns": time.monotonic_ns()}
        def handoff(_joints):
            self.servo.motion_epoch += 1
            return POSE
        self.servo._current_tcp_pose = handoff
        self.assertIsNone(self.servo.web_anchor("test", "pico"))

    def test_repeated_stop_does_not_reopen_confirmed_hold_or_demote_fault(self):
        for state in ('HOLD_READY', 'FAULT'):
            self.servo.trajectory_state = state
            self.servo._invalidate_motion('repeated session cleanup')
            self.assertEqual(self.servo.trajectory_state, state)
            self.assertIsNone(self.servo.command)
        self.servo.trajectory_state = 'RUNNING'
        self.servo._invalidate_motion('moving stop still brakes')
        self.assertEqual(self.servo.trajectory_state, 'BRAKING')

    def test_sender_uses_outer_cpv_bounds_without_changing_pink_bounds(self):
        requests = []
        solve = self.servo.solver.solve_current
        self.servo.solver.solve_current = lambda request, timeout: (requests.append(request) or solve(request, timeout))
        self.step()
        data = self.servo.supervisor.limit_data
        reference = self.hardware.publish_servo_position.call_args.args[0]["cpv_reference"]
        self.assertEqual(requests[0]["soft_lower_rad"], data["soft_lower_rad"])
        self.assertEqual(requests[0]["soft_upper_rad"], data["soft_upper_rad"])
        self.assertEqual(reference["lower_rad"], data["cpv_lower_rad"])
        self.assertEqual(reference["upper_rad"], data["cpv_upper_rad"])
        for lo, soft_lo, soft_hi, hi, hard_lo, hard_hi in zip(
                reference["lower_rad"], data["soft_lower_rad"], data["soft_upper_rad"],
                reference["upper_rad"], data["effective_lower_rad"], data["effective_upper_rad"]):
            self.assertLess(hard_lo, lo)
            self.assertLess(lo, soft_lo)
            self.assertLess(soft_hi, hi)
            self.assertLess(hi, hard_hi)
    def test_tuning_during_solve_takes_effect_as_one_group_next_cycle(self):
        self.raw_velocity = [0.] * 7
        old = self.servo.tuning.public()["running"]
        new = {**old, "frame_gain": .5, "posture_cost": .002,
               "arrival_position_tolerance_m": .003}
        requests = []
        solve = self.solve_current
        def capture(request, timeout):
            requests.append(request)
            self.servo.tuning.apply(new)
            result = solve(request, timeout)
            result.update(position_error_m=.001, orientation_error_rad=0.)
            return result
        self.servo.solver.solve_current = capture
        self.step()
        self.assertEqual(requests[0]["frame_gain"], old["frame_gain"])
        self.assertEqual(requests[0]["posture_cost"], old["posture_cost"])
        # This cycle still uses the old position tolerance, so cannot start
        # the arrival timer even though the new tolerance was published.
        self.assertEqual(self.servo._arrival_since_monotonic_ns, 0)
        self.step()
        self.assertEqual(requests[1]["frame_gain"], new["frame_gain"])
        self.assertEqual(requests[1]["posture_cost"], new["posture_cost"])
        self.assertGreater(self.servo._arrival_since_monotonic_ns, 0)

    def test_shipped_acceleration_reaches_solver_dispatch_and_profile_sync(self):
        shipped = json.loads((ROOT / "config/osc.json").read_text(encoding="utf-8"))
        acceleration = shipped["solver"]["joint_acceleration_limit_rad_s2"]
        self.assertEqual(acceleration, 10.0)
        self.assertEqual(shipped["hardware_limits"]["acceleration_rad_s2"], [10.0] * 7)
        self.servo.config["solver"]["joint_acceleration_limit_rad_s2"] = acceleration
        authority = self.servo.authority.initialize_fixed()
        self.servo.supervisor.configure(authority, [1.0] * 7, [acceleration] * 7)
        runtime = object.__new__(OscRuntime)
        runtime._servo = self.servo
        self.assertEqual(runtime.cpv_limits()[1], 10.0)
        solve = self.servo.solver.solve_current
        requests = []
        def capture(request, timeout):
            requests.append(request)
            return solve(request, timeout)
        self.servo.solver.solve_current = capture
        result = self.step()
        self.assertEqual(requests[0]["joint_acceleration_limit_rad_s2"], [10.0] * 7)
        published = self.hardware.publish_servo_position.call_args.args[0]
        self.assertEqual(published["max_joint_acceleration_rad_s2"], 10.0)
        for q, velocity in zip(result["final_joint_target_rad"], result["final_joint_velocity_rad_s"]):
            self.assertAlmostEqual(velocity, .2)
            self.assertAlmostEqual(q, .104)
        self.servo.session["execution_mode"] = "shadow"
        self.servo._initialize_trajectory(self.q)
        self.servo.shadow_joints = list(self.q)
        self.hardware.publish_servo_position.reset_mock()
        shadow_result = self.step()
        self.assertEqual(shadow_result["final_joint_velocity_rad_s"], result["final_joint_velocity_rad_s"])
        self.assertEqual(shadow_result["final_joint_target_rad"], result["final_joint_target_rad"])
        self.hardware.publish_servo_position.assert_not_called()

    def test_shadow_matches_hardware_command(self):
        hardware_result = dict(self.step())
        self.servo.session["execution_mode"] = "shadow"
        self.servo._initialize_trajectory(self.q)
        self.servo.shadow_joints = list(self.q)
        self.hardware.publish_servo_position.reset_mock()
        shadow_result = self.step()
        self.assertEqual(shadow_result["final_joint_target_rad"], hardware_result["final_joint_target_rad"])
        self.assertEqual(shadow_result["final_joint_velocity_rad_s"], hardware_result["final_joint_velocity_rad_s"])
        self.hardware.publish_servo_position.assert_not_called()

    def test_shipped_joint_speed_is_shared_by_solver_sender_and_profile(self):
        from motion.osc import DEFAULT_JOINT_SPEED_RAD_S
        shipped = json.loads((ROOT / 'config/osc.json').read_text(encoding='utf-8'))
        self.assertEqual(DEFAULT_JOINT_SPEED_RAD_S, 2.0)
        self.assertEqual(shipped['limits']['joint_speed_rad_s'], 2.0)
        self.assertEqual(shipped['hardware_limits']['speed_rad_s'], [2.0]*7)
        self.servo.config['hardware_limits'] = shipped['hardware_limits']
        self.servo.limits['joint_speed_rad_s'] = 2.0
        authority = self.servo.authority.initialize_fixed()
        self.servo.supervisor.configure(authority, [2.0]*7, [10.0]*7)
        runtime = object.__new__(OscRuntime);runtime._servo = self.servo
        self.assertEqual(runtime.cpv_limits()[0], 2.0)
        requests=[];solve=self.servo.solver.solve_current
        self.servo.solver.solve_current=lambda r,t: (requests.append(r) or solve(r,t))
        self.step()
        self.assertEqual(requests[0]['joint_speed_limit_rad_s'], [2.0]*7)
        self.assertEqual(self.hardware.publish_servo_position.call_args.args[0]['max_joint_speed_rad_s'], 2.0)

    def test_missing_solver_brakes_with_existing_acceleration_limit(self):
        self.fresh_solver = False
        self.servo.last_sent_velocity = [0.1] * 7
        self.servo.trajectory["velocity_rad_s"] = [0.1] * 7
        result = self.step()
        for velocity in result["final_joint_velocity_rad_s"]:
            self.assertAlmostEqual(velocity, 0.06)
        self.assertIn("acceleration-limited braking", self.servo.last_result["supervisor"]["reason"])

    def test_final_gate_clips_outward_velocity_after_acceleration_clamp(self):
        self.q[0] = 1.02
        self.servo.last_sent_velocity = [0.5] + [0.0] * 6
        self.servo.trajectory["velocity_rad_s"] = list(self.servo.last_sent_velocity)
        result = self.step()
        self.assertTrue(self.servo.last_result["ok"], self.servo.last_result)
        self.assertTrue(self.servo.last_result["gate_limited"])
        self.assertEqual(result["final_joint_velocity_rad_s"][0], 0.0)
        # A safety-clipped velocity freezes the reference; it does not reset
        # the command position to a different feedback sample.
        self.assertEqual(result["final_joint_target_rad"][0], self.servo.trajectory["position_rad"][0])

    def test_hard_stale_feedback_publishes_zero_and_faults(self):
        self.feedback_age = 0.2
        result = self.step()
        self.assertEqual(self.servo.trajectory_state, "FAULT")
        self.assertEqual(result["final_joint_velocity_rad_s"], [0.0] * 7)
        self.assertEqual(result["final_joint_target_rad"], self.q)
        self.assertFalse(self.hardware.publish_servo_position.call_args.args[0]["gate_ok"])

    def test_soft_stale_feedback_derates_without_fault(self):
        self.feedback_age = 0.1
        self.servo.last_sent_velocity = [0.5] * 7
        self.servo.trajectory["velocity_rad_s"] = [0.5] * 7
        self.step()
        self.assertEqual(self.servo.trajectory_state, "RUNNING")
        self.assertTrue(self.servo.last_result["ok"])
        self.assertLess(self.servo.last_result["supervisor"]["feedback_velocity_scale"], 1.0)
        self.assertLess(self.servo.last_output["final_joint_velocity_rad_s"][0], 0.5)
        self.assertEqual(self.servo.last_sent_velocity[0], 0.5)  # Not sent yet.

    def test_revoked_authority_freezes_without_publication(self):
        self.hardware.servo_can_write.return_value = False
        self.step()
        self.hardware.publish_servo_position.assert_not_called()
        self.assertEqual(self.servo.trajectory_state, "HOLD_READY")
        self.assertEqual(self.servo.trajectory["position_rad"], self.q)

    def test_braking_waits_for_final_publication_before_hold(self):
        self.servo.trajectory_state = "BRAKING"
        self.servo.command = None
        self.servo.last_sent_velocity = [0.1] * 7
        self.servo.trajectory["velocity_rad_s"] = [0.1] * 7
        from motion.osc_cpv_reference import CpvReference
        reference = CpvReference()
        reference.commit(dict(position_rad=list(self.q), velocity_rad_s=[.1]*7,
            acceleration_rad_s2=[0.0]*7, epoch=self.servo.motion_epoch,
            reference_id=self.servo._cpv_reference_id, started_perf_ns=0))
        self.hardware.servo_transport_diagnostics.side_effect = lambda: {"cpv_reference": reference.snapshot()}
        clock = [0]
        def send(command, session_id, epoch):
            clock[0] += 20_000_000
            candidate = reference.prepare(command['cpv_reference'], command['joint_velocity_rad_s'],
                started_perf_ns=clock[0], epoch=epoch, max_speed=1.0, max_acceleration=2.0)
            reference.commit(candidate)
            return {"mailbox_revision": clock[0]}
        self.hardware.publish_servo_position.side_effect = send
        for _ in range(5):
            self.step()
            if self.servo.trajectory_state == "HOLD_READY":
                break
        self.assertEqual(self.servo.trajectory_state, "HOLD_READY")
        self.assertEqual(self.servo.last_sent_velocity, [0.0] * 7)
        self.hardware.wait_for_servo_result.assert_called_once()
        self.hardware.latch_osc_hold.assert_called_once_with("osc braking settled")
        methods = [call[0] for call in self.hardware.mock_calls]
        self.assertLess(methods.index("wait_for_servo_result"), methods.index("latch_osc_hold"))

    def test_pending_publication_never_advances_reference_history(self):
        requests = []
        solve = self.servo.solver.solve_current
        self.servo.solver.solve_current = lambda r,t: (requests.append(r) or solve(r,t))
        for _ in range(3):
            self.step()
        self.assertEqual(self.servo.last_sent_velocity, [0.0]*7)
        self.assertEqual(self.servo.trajectory['position_rad'], self.q)
        self.assertTrue(all(r['last_sent_joint_velocity_rad_s']==[0.0]*7 for r in requests))

    def test_solver_uses_confirmed_reference_not_feedback_prediction(self):
        reference = dict(epoch=self.servo.motion_epoch, reference_id=self.servo._cpv_reference_id,
            position_rad=[.2]*7, velocity_rad_s=[.03]*7, acceleration_rad_s2=[0.0]*7)
        self.hardware.servo_transport_diagnostics.return_value = {'cpv_reference': reference}
        requests = []
        solve = self.servo.solver.solve_current
        self.servo.solver.solve_current = lambda r,t: (requests.append(r) or solve(r,t))
        self.step()
        self.assertEqual(requests[0]['joint_angles_rad'], reference['position_rad'])
        self.assertEqual(requests[0]['last_sent_joint_velocity_rad_s'], reference['velocity_rad_s'])
        self.assertEqual(requests[0]['measured_joint_angles_rad'], self.q)
        self.assertTrue(requests[0]['report_measured_error'])
        self.assertEqual(self.servo.last_sent_velocity, reference['velocity_rad_s'])
        self.assertEqual(self.servo.trajectory['position_rad'], reference['position_rad'])

    def test_old_reference_cannot_cross_hold_reanchor_or_epoch(self):
        old_id = self.servo._cpv_reference_id
        self.servo._initialize_trajectory(self.q)
        self.assertNotEqual(self.servo._cpv_reference_id, old_id)
        self.hardware.servo_transport_diagnostics.return_value = {'cpv_reference': dict(
            epoch=self.servo.motion_epoch, reference_id=old_id,
            position_rad=[.9]*7, velocity_rad_s=[.5]*7)}
        self.step()
        self.assertEqual(self.servo.last_sent_velocity, [0.0]*7)
        self.assertEqual(self.servo.trajectory['position_rad'], self.q)


if __name__ == "__main__":
    unittest.main()
