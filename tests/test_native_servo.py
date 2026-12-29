"""Native scheduling, bounded mailboxes and faults. No physical transport."""
from __future__ import annotations

from pathlib import Path
import sys
import time
import unittest

from motion.native_servo_shadow import ShadowCanOwner, load_native

ROOT = Path(__file__).resolve().parents[1]


class NativeServoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (ROOT / "runtime/native_servo/_nero_native_servo.pyd").is_file():
            raise unittest.SkipTest("native extension not built")
        cls.n = load_native(ROOT)

    def limits(self):
        l = self.n.Limits()
        for key, value in {
            "lower": -2.0, "upper": 2.0, "speed": 1.0, "acceleration": 10.0,
            "margin": .03, "torque": 2.0, "slew": 10.0,
        }.items():
            setattr(l, key, [value] * 7)
        return l

    def begin(self, mode=None, limits=None):
        self.l = limits or self.limits()
        self.s = self.n.Servo(100, self.l)
        self.s.start()
        self.addCleanup(self.s.close)
        self.assertTrue(self.s.arm(1, self.n.Mode.Mit if mode is None else mode))

    def feedback(self, q=0., speed=0.):
        f = self.n.Feedback()
        f.q, f.dq, f.tau = [q]*7, [speed]*7, [0.]*7
        f.stamp_ns, f.epoch = self.n.now_ns(), 1
        return self.s.feedback(f)

    def target(self, q=0., speed=.4, generation=1, epoch=1):
        t = self.n.Target()
        t.q, t.dq = [q]*7, [speed]*7
        t.stamp_ns, t.epoch, t.generation = self.n.now_ns(), epoch, generation
        return self.s.target(t)

    def gravity(self, torque=9., q=0.):
        g = self.n.Gravity()
        g.model_q, g.tau = [q]*7, [torque]*7
        g.stamp_ns, g.epoch = self.n.now_ns(), 1
        return self.s.gravity(g)

    def wait(self, predicate, timeout=.5):
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            value = predicate()
            if value:
                return value
            time.sleep(.001)
        self.fail(f"timeout, state {self.s.status().state}, reason {self.s.status().reason}")

    def test_native_clock_runs_when_python_holds_gil(self):
        self.s = self.n.Servo(100, self.limits())
        self.s.start()
        self.addCleanup(self.s.close)
        previous = sys.getswitchinterval()
        try:
            sys.setswitchinterval(.35)
            end = time.perf_counter() + .28
            while time.perf_counter() < end:
                pass
        finally:
            sys.setswitchinterval(previous)
        self.assertGreaterEqual(self.s.status().ticks, 22)

    def test_mit_first_frame_and_async_ack_then_brake_and_hold(self):
        self.begin()
        self.assertTrue(self.feedback())
        self.assertTrue(self.gravity())
        self.assertTrue(self.target())
        owner = ShadowCanOwner(self.n, self.s, self.l, lambda _: True)
        first = self.wait(lambda: owner.consume(1))
        self.assertEqual(first.q, [0.]*7)
        self.assertEqual(first.dq, [0.]*7)
        self.assertEqual(first.tau, [0.]*7)
        self.assertTrue(self.feedback())
        second = self.wait(lambda: owner.consume(1))
        self.assertGreater(second.dq[0], 0)
        self.assertLessEqual(second.dq[0], .10000001)
        self.assertTrue(all(0 < value <= .10000001 for value in second.tau))
        self.assertGreaterEqual(second.q[0], second.dq[0] * .01 / 2 - 1e-12)
        self.assertTrue(self.s.brake(1))
        self.assertFalse(self.target(generation=9))
        self.assertFalse(self.s.hold_confirmed(1))
        def complete_brake():
            self.feedback()
            self.gravity()
            owner.consume(1)
            return self.s.status().state == self.n.State.AwaitHold
        self.wait(complete_brake)
        self.assertTrue(self.s.hold_confirmed(1))
        self.assertEqual(self.s.status().state, self.n.State.HoldReady)
        self.assertIsNone(self.s.take(1, 0))

    def test_latest_mailbox_overwrites_and_revocation_fences_inflight(self):
        self.begin(self.n.Mode.Cpv)
        self.feedback()
        self.target(generation=30)
        first = self.wait(lambda: self.s.take(1, 0))
        self.assertFalse(self.target(generation=29))
        self.assertFalse(self.target(generation=32, epoch=2))
        self.target(generation=31)
        time.sleep(.035)
        self.assertIsNone(self.s.take(1, first.sequence))
        self.assertTrue(self.s.acknowledge(1, first.sequence, True))
        newest = self.wait(lambda: self.s.take(1, first.sequence))
        self.assertGreater(newest.sequence, first.sequence + 1)
        self.assertEqual(newest.generation, 31)
        self.assertTrue(self.s.revoke(1))
        self.assertFalse(self.s.acknowledge(1, newest.sequence, True))
        self.assertIsNone(self.s.take(1, 0))

    def test_failed_send_latches_fault(self):
        self.begin(self.n.Mode.Cpv)
        self.feedback()
        self.target()
        owner = ShadowCanOwner(self.n, self.s, self.l, lambda _: False)
        def faulted():
            owner.consume(1)
            return self.s.status().state == self.n.State.Fault
        self.wait(faulted)
        self.assertEqual(self.s.status().reason, self.n.Reason.TransportFailed)
        self.assertIsNone(self.s.take(1, 0))

    def test_stale_feedback_and_expired_output_are_rejected(self):
        limits = self.limits()
        limits.feedback_ttl_ns = 45_000_000
        limits.command_ttl_ns = 8_000_000
        self.begin(self.n.Mode.Cpv, limits)
        self.feedback()
        self.target()
        self.wait(lambda: self.s.status().state == self.n.State.Fault)
        self.assertEqual(self.s.status().reason, self.n.Reason.FeedbackExpired)
        self.assertIsNone(self.s.take(1, 0))

    def test_no_can_ack_does_not_block_native_ticks(self):
        limits = self.limits()
        limits.transport_watchdog_ns = 90_000_000
        self.begin(self.n.Mode.Cpv, limits)
        self.feedback()
        self.target()
        pending = self.wait(lambda: self.s.take(1, 0))
        previous_ticks = self.s.status().ticks
        def expired():
            self.feedback()
            self.target()
            return self.s.status().state == self.n.State.Fault
        self.wait(expired)
        self.assertGreaterEqual(self.s.status().ticks - previous_ticks, 5)
        self.assertEqual(self.s.status().reason, self.n.Reason.TransportExpired)
        self.assertFalse(self.s.acknowledge(1, pending.sequence, True))

    def test_delayed_can_ack_slows_phase_without_resetting_reference(self):
        limits = self.limits()
        limits.command_ttl_ns = 25_000_000
        limits.phase_lag_soft_ns = 15_000_000
        self.begin(self.n.Mode.Cpv, limits)
        self.feedback()
        self.target(speed=.15)
        first = self.wait(lambda: self.s.take(1, 0))
        self.assertEqual(first.dq, [0.] * 7)
        self.assertTrue(self.s.acknowledge(1, first.sequence, True))
        second = self.wait(lambda: self.s.take(1, first.sequence))
        def phase_falls():
            self.feedback()
            self.target(speed=.15)
            return self.s.status().phase_scale < .86
        self.wait(phase_falls)
        self.assertTrue(self.s.acknowledge(1, second.sequence, True))
        latest = self.wait(lambda: self.s.take(1, second.sequence))
        self.assertGreater(latest.sequence, second.sequence + 1)
        self.assertGreater(latest.q[0], second.q[0])
        elapsed = (latest.stamp_ns - second.stamp_ns) / 1e9
        self.assertLessEqual(latest.q[0] - second.q[0], .15 * elapsed + 1e-8)

    def test_target_timeout_brakes_and_requires_hold_confirmation(self):
        limits = self.limits()
        limits.target_ttl_ns = 30_000_000
        self.begin(self.n.Mode.Cpv, limits)
        self.feedback()
        self.target(speed=0.0)
        owner = ShadowCanOwner(self.n, self.s, self.l, lambda _: True)
        def awaiting_hold():
            self.feedback()
            owner.consume(1)
            return self.s.status().state == self.n.State.AwaitHold
        self.wait(awaiting_hold)
        self.assertEqual(self.s.status().reason, self.n.Reason.TargetExpired)
        self.assertIsNone(self.s.take(1, 0))
        self.assertFalse(self.s.hold_confirmed(2))
        self.assertTrue(self.s.hold_confirmed(1))

    def test_gravity_feedback_mismatch_faults(self):
        self.begin()
        self.feedback()
        self.target()
        self.gravity(q=.2)
        self.wait(lambda: self.s.status().state == self.n.State.Fault)
        self.assertEqual(self.s.status().reason, self.n.Reason.GravityInvalid)
        self.assertIsNone(self.s.take(1, 0))
