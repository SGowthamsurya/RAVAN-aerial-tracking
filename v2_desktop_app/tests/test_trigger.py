import dataclasses
import time
from typing import List

import numpy as np

import config as C
from tracker import TargetObservation, TargetState as S
from trigger import TriggerLogic, TriggerSequencer, TriggerStatus


class FakeSeq:
    """Stands in for TriggerSequencer: records fire() calls, never blocks."""

    def __init__(self):
        self.busy = False
        self.calls = []

    def fire(self, seq, dwell):
        self.calls.append((list(seq), dwell))
        return True


def obs(state=S.TRACKING, measured=True, conf=0.9, center=(640.0, 360.0), friendly=False):
    return TargetObservation(state=state, measured=measured, conf=conf, center=center, friendly_present=friendly,
                             box=np.array([600, 330, 680, 390.0]))


# TriggerLogic (manual / original "auto") is tested with its classic settings; the shipped config uses the auto_aim shot cycle
# (aiming.py, tests/test_aiming.py).
CLASSIC = dict(trigger_mode="auto", trigger_stable_s=2.0, trigger_sequence_deg=[10.0, 100.0, 90.0, 45.0, 10.0], trigger_step_s=1.0,
               trigger_cooldown_s=10.0, trigger_rest_deg=10.0)


def cfg(**kw):
    return dataclasses.replace(C.Config(), trigger_enabled=True, **{**CLASSIC, **kw})


def run_frames(tl, seconds, ob=None, err=(0.0, 0.0), start=0.0, fps=30.0):
    t = start
    for _ in range(int(seconds * fps)):
        t += 1 / fps
        tl.update(ob or obs(), err, t)
    return t


# ------------------------------------------------------------------ decision logic
def test_disabled_by_default_never_fires():
    seq = FakeSeq()
    tl = TriggerLogic(dataclasses.replace(C.Config(), trigger_enabled=False), seq)     # TRIGGER_ENABLED=false -> nothing can fire
    assert tl.status is TriggerStatus.DISABLED and tl.arm() is False
    run_frames(tl, 5.0)
    assert seq.calls == []


def test_must_be_armed():
    seq = FakeSeq()
    tl = TriggerLogic(cfg(trigger_mode="auto"), seq)
    run_frames(tl, 5.0)
    assert seq.calls == []


def test_auto_fires_after_stable_lock_then_requires_rearm():
    seq = FakeSeq()
    tl = TriggerLogic(cfg(trigger_mode="auto"), seq)
    tl.arm()
    t = run_frames(tl, 1.5)
    assert seq.calls == []                                     # not yet: needs trigger_stable_s = 2.0
    t = run_frames(tl, 1.0, start=t)
    assert len(seq.calls) == 1 and seq.calls[0][0] == [10.0, 100.0, 90.0, 45.0, 10.0]
    assert not tl.armed                                        # single shot: operator must re-arm
    run_frames(tl, 5.0, start=t)
    assert len(seq.calls) == 1


def test_movement_restarts_the_stability_clock():
    seq = FakeSeq()
    tl = TriggerLogic(cfg(trigger_mode="auto"), seq)
    tl.arm()
    t = 0.0
    x = 640.0
    for i in range(150):                                       # 5 s, but the box jumps 12 px every ~1 s
        t += 1 / 30
        if i % 30 == 29:
            x += 12.0
        tl.update(obs(center=(x, 360.0)), (0.0, 0.0), t)
    assert seq.calls == []


def test_target_vanishing_for_a_long_time_does_not_fire_on_return():
    """Regression for original bug B8: after 10 s without the Foe, a Foe at the same spot fired instantly."""
    seq = FakeSeq()
    tl = TriggerLogic(cfg(trigger_mode="auto"), seq)
    tl.arm()
    t = run_frames(tl, 1.0)                                    # 1 s stable
    t = run_frames(tl, 10.0, ob=obs(state=S.SEARCHING, measured=False), start=t)
    t = run_frames(tl, 0.5, start=t)                           # back at the same spot
    assert seq.calls == []
    t = run_frames(tl, 2.0, start=t)
    assert len(seq.calls) == 1                                 # only after a fresh full stability period


def test_friendly_in_view_inhibits():
    seq = FakeSeq()
    tl = TriggerLogic(cfg(trigger_mode="auto"), seq)
    tl.arm()
    run_frames(tl, 6.0, ob=obs(friendly=True))
    assert seq.calls == []
    tl2 = TriggerLogic(cfg(trigger_mode="auto", trigger_inhibit_on_friendly=False), FakeSeq())
    tl2.arm()
    run_frames(tl2, 3.0, ob=obs(friendly=True))
    assert len(tl2.sequencer.calls) == 1


def test_off_centre_target_does_not_fire():
    seq = FakeSeq()
    tl = TriggerLogic(cfg(trigger_mode="auto"), seq)
    tl.arm()
    run_frames(tl, 5.0, err=(40.0, 0.0))                        # 40 px off centre > TRIGGER_CENTER_PX (10)
    assert seq.calls == []


def test_coasting_or_low_confidence_does_not_fire():
    for ob in (obs(measured=False), obs(conf=0.4), obs(state=S.REACQUIRING)):
        seq = FakeSeq()
        tl = TriggerLogic(cfg(trigger_mode="auto"), seq)
        tl.arm()
        run_frames(tl, 5.0, ob=ob)
        assert seq.calls == []


def test_manual_mode_needs_an_operator_request_and_interlocks():
    seq = FakeSeq()
    tl = TriggerLogic(cfg(trigger_mode="manual"), seq)
    tl.arm()
    t = run_frames(tl, 5.0)
    assert seq.calls == []                                     # armed + locked is not enough in manual mode
    tl.request_manual_fire()
    run_frames(tl, 0.1, start=t)
    assert len(seq.calls) == 1


def test_manual_request_is_refused_if_conditions_fail_and_not_remembered():
    seq = FakeSeq()
    tl = TriggerLogic(cfg(trigger_mode="manual"), seq)
    tl.arm()
    tl.request_manual_fire()
    t = run_frames(tl, 0.2, ob=obs(friendly=True))
    assert seq.calls == []
    run_frames(tl, 1.0, start=t)                               # conditions fine again, but the old request must be gone
    assert seq.calls == []


def test_link_or_motion_interlock_disarms():
    seq = FakeSeq()
    ok = {"v": True}
    tl = TriggerLogic(cfg(trigger_mode="auto"), seq, interlock_ok=lambda: ok["v"])
    tl.arm()
    t = run_frames(tl, 1.0)
    ok["v"] = False
    t = run_frames(tl, 0.1, start=t)
    assert not tl.armed
    ok["v"] = True
    run_frames(tl, 5.0, start=t)
    assert seq.calls == []                                     # does not silently re-arm


def test_cooldown_between_shots():
    seq = FakeSeq()
    tl = TriggerLogic(cfg(trigger_mode="manual", trigger_rearm_after_fire=False, trigger_cooldown_s=10.0), seq)
    tl.arm()
    tl.request_manual_fire()
    t = run_frames(tl, 0.1)
    assert len(seq.calls) == 1
    tl.request_manual_fire()
    t = run_frames(tl, 1.0, start=t)
    assert len(seq.calls) == 1                                 # still cooling down
    tl.request_manual_fire()
    run_frames(tl, 0.1, start=t + 10.0)
    assert len(seq.calls) == 2


# ------------------------------------------------------------------ sequencer thread
def test_sequencer_runs_steps_off_thread_and_ends_at_rest():
    sent: List[float] = []
    sq = TriggerSequencer(lambda a: sent.append(a) or True, rest_deg=10.0)
    sq.start()
    t0 = time.perf_counter()
    assert sq.fire([10, 100, 90, 45, 10], 0.05) is True
    assert time.perf_counter() - t0 < 0.02                     # fire() returns immediately (original blocked 5 s)
    assert sq.fire([1], 0.05) is False                         # busy
    deadline = time.time() + 2.0
    while sq.busy and time.time() < deadline:
        time.sleep(0.01)
    assert sent == [10, 100, 90, 45, 10, 10.0] and sq.completed == 1
    sq.stop()
    assert not sq.is_alive()


def test_sequencer_abort_returns_to_rest_immediately():
    sent: List[float] = []
    sq = TriggerSequencer(lambda a: sent.append(a) or True, rest_deg=10.0)
    sq.start()
    sq.fire([100, 90, 45], 5.0)
    time.sleep(0.1)
    t0 = time.perf_counter()
    sq.abort()
    while sq.busy and time.perf_counter() - t0 < 1.0:
        time.sleep(0.005)
    assert not sq.busy and time.perf_counter() - t0 < 0.5
    assert sent == [100, 10.0] and sq.aborted == 1
    sq.stop()


def test_sequencer_refused_command_aborts_but_still_rests():
    sent = []
    sq = TriggerSequencer(lambda a: (sent.append(a), False)[1], rest_deg=10.0)
    sq.start()
    sq.fire([100, 90], 0.01)
    deadline = time.time() + 1.0
    while sq.busy and time.time() < deadline:
        time.sleep(0.005)
    assert sent[0] == 100 and sq.aborted == 1
    sq.stop()
