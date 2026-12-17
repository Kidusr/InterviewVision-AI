"""Tests for identity verification, feed integrity and gaze patterns.

Each detector is tested on what it should catch and on ordinary behaviour it should not flag.
"""

import os
import unittest

import cv2
import numpy as np

from analytics.behavior_engine import BehaviorEngine
from analytics.feed_integrity import FeedIntegrityMonitor, find_virtual_cameras
from analytics.gaze_patterns import GazePatternAnalyzer, edge_intruders
from config import FeedIntegrityConfig, GazePatternConfig, default_config
from detectors.face_gaze_estimator import FaceGazeResult
from detectors.pose_estimator import PoseResult
from detectors.yolo_detector import DetectionItem, YOLOResult

FPS = 15.0
RNG = np.random.default_rng(0)


def room(seed=1, w=640, h=360):
    """A textured synthetic room (blocks of different brightness)."""
    r = np.random.default_rng(seed)
    small = r.integers(40, 220, size=(9, 16), dtype=np.uint8)
    img = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 4), cv2.COLOR_GRAY2BGR)


def live(frame, sigma=3.0):
    """Adds per-frame sensor noise, as every real camera produces."""
    noise = RNG.normal(0, sigma, frame.shape)
    return np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)


FACE = (260, 100, 380, 240)
PERSON = (220, 80, 420, 360)


def face_frame(base, texture_shift=0):
    f = base.copy()
    x1, y1, x2, y2 = FACE
    patch = np.roll(room(seed=7, w=x2 - x1, h=y2 - y1), texture_shift, axis=1)
    f[y1:y2, x1:x2] = patch
    return f


def smooth_clip(n, seed=3):
    """Frames whose face region changes smoothly and never repeats (like real motion):
    a low-frequency pattern interpolated between random keyframes every 0.5 s."""
    r = np.random.default_rng(seed)
    base = room()
    x1, y1, x2, y2 = FACE
    keys = [cv2.resize(r.uniform(-40, 40, (4, 4)).astype(np.float32), (x2 - x1, y2 - y1)) for _ in range(n // 7 + 2)]
    frames = []
    for i in range(n):
        k, a = divmod(i, 7)
        pat = keys[k] * (1 - a / 7) + keys[k + 1] * (a / 7)
        f = face_frame(base)
        f[y1:y2, x1:x2] = np.clip(f[y1:y2, x1:x2] + pat[..., None], 0, 255).astype(np.uint8)
        frames.append(f)
    return frames


class TestFeedLiveness(unittest.TestCase):
    def run_monitor(self, frames, mon=None, **kw):
        mon = mon or FeedIntegrityMonitor(FeedIntegrityConfig())
        seen, sig = set(), None
        for i, f in enumerate(frames):
            sig = mon.update(
                f, i / FPS, kw.get("face", FACE), kw.get("person", PERSON), eyes_closed=False, eyes_reliable=False
            )
            seen |= set(sig.active)
        return seen, sig, mon

    def test_frozen_feed_detected(self):
        still = face_frame(room())
        seen, _, _ = self.run_monitor([still] * int(4 * FPS))
        self.assertIn("FROZEN_FEED", seen)

    def test_live_feed_not_frozen(self):
        base = face_frame(room())
        seen, _, _ = self.run_monitor([live(base) for _ in range(int(6 * FPS))])
        self.assertNotIn("FROZEN_FEED", seen)
        self.assertNotIn("LOOPED_FEED", seen)

    def test_looped_recording_detected(self):
        clip = smooth_clip(int(5 * FPS))
        clip = [live(f) for f in clip] + [live(f) for f in clip] + [live(f) for f in clip]
        seen, _, _ = self.run_monitor(clip)  # the same 5 s replayed, re-encoded each time
        self.assertIn("LOOPED_FEED", seen)
        self.assertNotIn("FROZEN_FEED", seen)

    def test_natural_motion_is_not_a_loop(self):
        frames = [live(f) for f in smooth_clip(int(15 * FPS), seed=5)]
        seen, _, _ = self.run_monitor(frames)
        self.assertNotIn("LOOPED_FEED", seen)

    def test_sitting_still_is_not_a_loop(self):
        """Real webcam: someone holding still for long stretches between movements."""
        moving = smooth_clip(int(3 * FPS), seed=11)
        still = [moving[-1]] * int(8 * FPS)
        frames = [live(f) for f in moving + still + smooth_clip(int(3 * FPS), seed=12) + still]
        seen, _, _ = self.run_monitor(frames)
        self.assertNotIn("LOOPED_FEED", seen)

    def test_fast_blinks_between_frames_count(self):
        """At ~13 fps a blink is often only a partial lid dip in one frame."""
        mon = FeedIntegrityMonitor(FeedIntegrityConfig())
        base = face_frame(room())
        seen = set()
        for i in range(int(75 * FPS)):
            t = i / FPS
            dip = i % int(4 * FPS) == 0
            sig = mon.update(
                live(base), t, FACE, PERSON, eyes_closed=False, eyes_reliable=True, blink_score=0.45 if dip else 0.1
            )
            seen |= set(sig.active)
        self.assertNotIn("NO_BLINKING", seen)

    def test_no_blinking(self):
        mon = FeedIntegrityMonitor(FeedIntegrityConfig())
        sig = None
        for i in range(int(65 * FPS)):
            sig = mon.update(live(face_frame(room())), i / FPS, FACE, PERSON, eyes_closed=False, eyes_reliable=True)
        self.assertIn("NO_BLINKING", sig.active)

    def test_normal_blinking(self):
        mon = FeedIntegrityMonitor(FeedIntegrityConfig())
        base = face_frame(room())
        seen = set()
        for i in range(int(60 * FPS)):
            t = i / FPS
            closed = (t % 4.0) < 0.15  # a blink every 4 s
            sig = mon.update(live(base), t, FACE, PERSON, eyes_closed=closed, eyes_reliable=True)
            seen |= set(sig.active)
        self.assertNotIn("NO_BLINKING", seen)


class TestFeedEnvironment(unittest.TestCase):
    def test_camera_moved(self):
        mon = FeedIntegrityMonitor(FeedIntegrityConfig())
        a, b = face_frame(room(seed=1)), face_frame(room(seed=2))
        events, seen = 0, set()
        for i in range(int(8 * FPS)):
            f = a if i < 3 * FPS else b
            sig = mon.update(live(f), i / FPS, FACE, PERSON, False, False)
            events += sig.camera_moved_event
            seen |= set(sig.active)
        self.assertIn("CAMERA_MOVED", seen)
        self.assertEqual(events, 1)

    def test_candidate_close_up_moving_arms_is_not_camera_moved(self):
        """Sitting ~40 cm away: arms, hair and leaning change the background next to the
        candidate, but most of the room stays the same."""
        mon = FeedIntegrityMonitor(FeedIntegrityConfig())
        base = face_frame(room(seed=1))
        other = room(seed=9)
        seen = set()
        for i in range(int(10 * FPS)):
            f = base.copy()
            if (i // 15) % 2:  # arm swinging out to one side
                f[120:360, 470:560] = other[120:360, 470:560]
            if (i // 20) % 2:  # leaning: shoulder covers the other side
                f[150:360, 90:220] = other[150:360, 90:220]
            seen |= set(mon.update(live(f), i / FPS, FACE, PERSON, False, False).active)
        self.assertNotIn("CAMERA_MOVED", seen)

    def test_lighting_change_is_not_camera_moved(self):
        mon = FeedIntegrityMonitor(FeedIntegrityConfig())
        base = face_frame(room(seed=1))
        seen = set()
        for i in range(int(8 * FPS)):
            gain = 1.0 if i < 3 * FPS else 0.6  # lights dimmed / auto-exposure
            f = np.clip(base.astype(np.float32) * gain + 10, 0, 255).astype(np.uint8)
            seen |= set(mon.update(live(f), i / FPS, FACE, PERSON, False, False).active)
        self.assertNotIn("CAMERA_MOVED", seen)
        self.assertNotIn("SCREEN_GLOW", seen)  # face and room changed together

    def test_candidate_moving_is_not_camera_moved(self):
        mon = FeedIntegrityMonitor(FeedIntegrityConfig())
        base = room(seed=1)
        seen = set()
        for i in range(int(8 * FPS)):
            dx = int(60 * np.sin(i / 10.0))
            face = (FACE[0] + dx, FACE[1], FACE[2] + dx, FACE[3])
            person = (PERSON[0] + dx, PERSON[1], PERSON[2] + dx, PERSON[3])
            f = base.copy()
            f[face[1] : face[3], face[0] : face[2]] = 200
            seen |= set(mon.update(live(f), i / FPS, face, person, False, False).active)
        self.assertNotIn("CAMERA_MOVED", seen)

    def test_auto_exposure_and_box_flicker_are_not_glow(self):
        """What a real webcam does at the start: exposure ramps up over a few seconds,
        and the person box is sometimes missing (body pixels near the face)."""
        mon = FeedIntegrityMonitor(FeedIntegrityConfig())
        base = face_frame(room(seed=1))
        x1, y1, x2, y2 = FACE
        base[y2:, x1 - 60 : x2 + 60] = 30  # dark clothes below the face
        seen = set()
        for i in range(int(20 * FPS)):
            t = i / FPS
            gain = min(1.0, 0.5 + 0.5 * t / 4.0)  # exposure settling over 4 s
            f = np.clip(base.astype(np.float32) * gain, 0, 255).astype(np.uint8)
            person = None if (i // 10) % 3 == 0 else PERSON  # box drops out now and then
            seen |= set(mon.update(live(f), t, FACE, person, False, False).active)
        self.assertNotIn("SCREEN_GLOW", seen)

    def test_plain_wall_is_not_camera_moved(self):
        mon = FeedIntegrityMonitor(FeedIntegrityConfig())
        seen = set()
        for i in range(int(8 * FPS)):
            f = np.full((360, 640, 3), 200, np.uint8)  # white wall
            x1, y1, x2, y2 = FACE
            f[y1:y2, x1:x2] = 150
            seen |= set(mon.update(live(f), i / FPS, FACE, PERSON, False, False).active)
        self.assertNotIn("CAMERA_MOVED", seen)

    def test_screen_glow_on_face(self):
        mon = FeedIntegrityMonitor(FeedIntegrityConfig())
        base = face_frame(room(seed=1))
        seen = set()
        for i in range(int(12 * FPS)):
            f = base.copy()
            if i >= 7 * FPS:
                x1, y1, x2, y2 = FACE
                f[y1:y2, x1:x2] = np.clip(f[y1:y2, x1:x2].astype(np.int32) + 60, 0, 255)
            seen |= set(mon.update(live(f), i / FPS, FACE, PERSON, False, False).active)
        self.assertIn("SCREEN_GLOW", seen)

    def test_virtual_camera_names(self):
        kw = FeedIntegrityConfig().virtual_camera_keywords
        hits = find_virtual_cameras(
            ["FaceTime HD Camera", "OBS Virtual Camera", "Camo", "USB Camera", "Logitech BRIO", "mmhmm"], kw
        )
        self.assertEqual(hits, ["OBS Virtual Camera", "Camo", "mmhmm"])


class TestGazePatterns(unittest.TestCase):
    def setUp(self):
        self.cfg = GazePatternConfig()
        self.an = GazePatternAnalyzer(self.cfg, pitch_down_deg=22.0)
        self.t = 0.0

    def step(self, yaw=0.0, pitch=0.0, on=True, hands=(), face=True, rel=1.0, h=720):
        sig = self.an.update(self.t, face, yaw, pitch, on, rel, list(hands), h)
        self.t += 1.0 / 30.0
        return sig

    def test_reading_lines_detected(self):
        seen = set()
        for _ in range(5):  # five lines of text
            for k in range(45):  # 1.5 s drift left -> right
                seen |= set(self.step(yaw=-10 + 20 * k / 45, on=False).active)
            for k in range(3):  # 0.1 s return sweep
                seen |= set(self.step(yaw=10 - 20 * (k + 1) / 3, on=False).active)
        self.assertIn("READING_PATTERN", seen)
        self.assertIn(
            "off-screen",
            self.an.update(self.t, True, -10, 0, False, 1.0, [], 720).active.get("READING_PATTERN", "off-screen"),
        )

    def test_reading_a_phone_with_small_sweeps(self):
        """Phone text lines are narrow: ~5 deg sweeps, only counted while the eyes are down."""

        def lines(eyes_down):
            seen = set()
            for _ in range(5):
                for k in range(30):
                    seen |= set(
                        self.an.update(
                            self.t, True, -2.5 + 5 * k / 30, -30, False, 1.0, [], 720, eyes_down=eyes_down
                        ).active
                    )
                    self.t += 1 / 30
                for k in range(3):
                    seen |= set(
                        self.an.update(
                            self.t, True, 2.5 - 5 * (k + 1) / 3, -30, False, 1.0, [], 720, eyes_down=eyes_down
                        ).active
                    )
                    self.t += 1 / 30
            return seen

        self.assertNotIn("READING_PATTERN", lines(False))
        self.an = GazePatternAnalyzer(self.cfg, pitch_down_deg=22.0)
        self.assertIn("READING_PATTERN", lines(True))

    def test_random_glances_are_not_reading(self):
        seen = set()
        for i in range(20):
            target = float(RNG.uniform(-15, 15))
            for _ in range(int(RNG.integers(10, 40))):  # fixate, then jump
                seen |= set(self.step(yaw=target + RNG.normal(0, 0.5)).active)
        self.assertNotIn("READING_PATTERN", seen)

    def test_unreliable_eyes_never_read(self):
        seen = set()
        for _ in range(5):
            for k in range(45):
                seen |= set(self.step(yaw=-10 + 20 * k / 45, rel=0.3).active)
            for k in range(3):
                seen |= set(self.step(yaw=10 - 20 * (k + 1) / 3, rel=0.3).active)
        self.assertNotIn("READING_PATTERN", seen)

    def test_offscreen_fixation(self):
        seen = set()
        for _ in range(4):  # 4 looks of 4 s at the same spot
            for _ in range(120):
                seen |= set(self.step(yaw=30 + RNG.normal(0, 1), pitch=-5, on=False).active)
            for _ in range(150):
                seen |= set(self.step().active)
        self.assertIn("OFFSCREEN_FIXATION", seen)

    def test_scattered_lookaways_are_not_fixation(self):
        seen = set()
        for i in range(8):  # 8 looks of 2 s, all different spots
            yaw, pitch = [(30, 0), (-30, 0), (0, 25), (0, -30), (25, 20), (-25, -20), (40, -10), (-40, 10)][i]
            for _ in range(60):
                seen |= set(self.step(yaw=yaw, pitch=pitch, on=False).active)
            for _ in range(150):
                seen |= set(self.step().active)
        self.assertNotIn("OFFSCREEN_FIXATION", seen)

    def test_hands_into_lap(self):
        seen = set()
        for _ in range(3):
            for _ in range(30):  # hands visible low in frame
                seen |= set(self.step(hands=[(600, 680)]).active)
            for _ in range(60):  # hands gone, looking down for 2 s
                seen |= set(self.step(pitch=-20, on=False).active)
        self.assertIn("LAP_ACTIVITY", seen)

    def test_hands_never_visible_is_normal(self):
        seen = set()
        for _ in range(6):  # typing below the frame, glancing at keyboard
            for _ in range(60):
                seen |= set(self.step(pitch=-20, on=False).active)
            for _ in range(60):
                seen |= set(self.step().active)
        self.assertNotIn("LAP_ACTIVITY", seen)

    def test_gesturing_hands_are_normal(self):
        seen = set()
        for _ in range(6):  # hands up while talking, then rest on desk in view
            for _ in range(30):
                seen |= set(self.step(hands=[(600, 400)]).active)
            for _ in range(30):
                seen |= set(self.step().active)
        self.assertNotIn("LAP_ACTIVITY", seen)


class TestEdgeIntruders(unittest.TestCase):
    def test_partial_person_at_edge(self):
        cand = DetectionItem(0, "person", 0.9, (500, 100, 800, 720))
        intruder = DetectionItem(0, "person", 0.45, (1210, 300, 1280, 720))
        arm = DetectionItem(0, "person", 0.5, (520, 400, 700, 720))  # part of the candidate
        far = DetectionItem(0, "person", 0.6, (100, 200, 160, 330))  # not at an edge
        out = edge_intruders([cand, intruder, arm, far], cand.bbox_xyxy, 1280, 720, 0.35, 0.02)
        self.assertEqual(out, [intruder])

    def test_candidate_filling_frame_is_not_intruder(self):
        cand = DetectionItem(0, "person", 0.9, (0, 0, 1280, 720))
        self.assertEqual(edge_intruders([cand], cand.bbox_xyxy, 1280, 720, 0.35, 0.02), [])


class TestLookingDown(unittest.TestCase):
    def _engine(self):
        cfg = default_config()
        return BehaviorEngine(cfg.analytics, cfg.thresholds, cfg.signals)

    def _frames(self, eng, plan):
        from analytics.calibration import CALIBRATED, CalibratedObservation

        yolo, face, pose = (
            YOLOResult(total_people_count=1),
            FaceGazeResult(face_detected=True, num_faces=1),
            PoseResult(pose_detected=True),
        )
        t = 0.0
        for direction, secs in plan:
            for _ in range(int(secs * FPS)):
                c = CalibratedObservation(
                    status=CALIBRATED,
                    face_present=True,
                    is_facing_screen=direction == "CENTER",
                    is_looking_at_screen=direction == "CENTER",
                    gaze_direction=direction,
                )
                eng.process_frame(yolo, face, pose, timestamp=t, calib=c)
                t += 1 / FPS
        return [a.alert_type for a in eng.compile_session_metrics().alerts]

    def test_looking_down_at_lap(self):
        types = self._frames(self._engine(), [("CENTER", 3), ("DOWN", 3), ("CENTER", 3)])
        self.assertIn("LOOKING_DOWN", types)
        self.assertNotIn("PROLONGED_LOOKING_AWAY", types)

    def test_three_down_glances(self):
        plan = [("CENTER", 3)] + [("DOWN", 1.5), ("CENTER", 5)] * 3
        types = self._frames(self._engine(), plan)
        self.assertIn("REPEATED_GLANCES", types)

    def test_three_side_glances_are_normal(self):
        plan = [("CENTER", 3)] + [("LEFT", 1.5), ("CENTER", 5)] * 3  # thinking, looking aside
        types = self._frames(self._engine(), plan)
        self.assertNotIn("REPEATED_GLANCES", types)

    def test_brief_glance_down_at_keyboard_is_normal(self):
        types = self._frames(self._engine(), [("CENTER", 3), ("DOWN", 1.5), ("CENTER", 5)])
        self.assertEqual(types, [])


class TestEngineIntegration(unittest.TestCase):
    def test_extra_signals_and_instant_events_are_scored(self):
        cfg = default_config()
        eng = BehaviorEngine(cfg.analytics, cfg.thresholds, cfg.signals)
        yolo = YOLOResult(total_people_count=1)
        face = FaceGazeResult(face_detected=True, num_faces=1)
        pose = PoseResult(pose_detected=True)
        for i in range(int(6 * FPS)):
            t = i / FPS
            extra = {"IDENTITY_MISMATCH": "different person"} if t >= 2 else {}
            eng.process_frame(yolo, face, pose, timestamp=t, extra_signals=extra)
        eng.record_instant("VIRTUAL_CAMERA", "OBS Virtual Camera")
        m = eng.compile_session_metrics(identity={"enabled": True})
        types = [a.alert_type for a in m.alerts]
        self.assertIn("IDENTITY_MISMATCH", types)
        self.assertIn("VIRTUAL_CAMERA", types)
        self.assertEqual(m.integrity_risk_level, "HIGH")
        self.assertIn("IDENTITY_MISMATCH", m.risk_breakdown)


# Tests below use the real face models and are skipped if they are unavailable.
def _identity_assets():
    try:
        import ultralytics

        img = os.path.join(os.path.dirname(ultralytics.__file__), "assets", "zidane.jpg")
    except Exception:  # pragma: no cover
        return None
    cfg = default_config().identity
    ok = os.path.exists(img) and os.path.exists(cfg.detector_path) and os.path.exists(cfg.recognizer_path)
    return img if ok else None


@unittest.skipUnless(_identity_assets(), "Identity models / sample image not available")
class TestIdentity(unittest.TestCase):
    """Two real people (zidane.jpg). Candidate A is enrolled; B swaps in."""

    @classmethod
    def setUpClass(cls):
        from detectors.identity import FaceIdentityVerifier

        cls.Verifier = FaceIdentityVerifier
        cls.cfg = default_config().identity
        img = cv2.imread(_identity_assets())
        v = FaceIdentityVerifier(cls.cfg, auto_download=False)
        faces = sorted(v.detect_faces(img), key=lambda f: -f[14])[:2]  # two most confident faces
        cls.img = img
        cls._det = v
        cls.boxes = [(f[0], f[1], f[0] + f[2], f[1] + f[3]) for f in faces]

    def seat(self, which, variant=None):
        """Places person `which` at the centre of a 1280x720 frame (a simple 'seat')."""
        x1, y1, x2, y2 = [int(v) for v in self.boxes[which]]
        bw, bh = x2 - x1, y2 - y1
        crop = self.img[max(0, y1 - bh // 2) : y2 + bh // 2, max(0, x1 - bw // 2) : x2 + bw // 2]
        crop = cv2.resize(crop, (360, min(600, int(360 * crop.shape[0] / crop.shape[1]))))
        if variant == "dark":
            crop = cv2.convertScaleAbs(crop, alpha=0.6, beta=-10)
        elif variant == "jpeg":
            crop = cv2.imdecode(cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 30])[1], 1)
        frame = np.full((720, 1280, 3), 90, np.uint8)
        ch, cw = crop.shape[:2]
        frame[100 : 100 + ch, 460 : 460 + cw] = crop
        # the face box, as the face tracker would report it
        f = max(self._det.detect_faces(frame), key=lambda r: r[14])
        return frame, (f[0], f[1], f[0] + f[2], f[1] + f[3])

    def run_seq(self, v, seq, t0=0.0):
        st, t = None, t0
        for which, variant in seq:
            f, box = self.seat(which, variant)
            st = v.update(f, box, t)
            t += 1.0
        return st, t

    def test_same_person_under_lighting_and_compression(self):
        v = self.Verifier(self.cfg, auto_download=False)
        st, _ = self.run_seq(v, [(0, None)] * 5 + [(0, "dark"), (0, "jpeg")] * 5)
        self.assertTrue(st.enrolled)
        self.assertEqual(st.mismatch_checks, 0)
        self.assertGreater(st.rolling_similarity, 0.6)

    def test_swap_flagged_with_personal_cutoff_and_stays_flagged(self):
        """A candidate scoring about 0.9 against themselves makes a newcomer at 0.29-0.45
        someone else, and the alert does not flicker off near the fixed cut-off."""
        v = self.Verifier(self.cfg, auto_download=False)
        st, t = self.run_seq(v, [(0, None)] * 12)
        self.assertGreater(v.mismatch_cutoff(), 0.45)
        v.similarity = lambda emb: 0.29
        f, box = self.seat(0)
        states = []
        for sim in (0.29, 0.31, 0.45, 0.33, 0.40, 0.29):
            v.similarity = (lambda s: (lambda emb: s))(sim)
            states.append(v.update(f, box, t).mismatch)
            t += 1.0
        self.assertTrue(all(states[1:]))

    def test_candidate_swap_detected(self):
        v = self.Verifier(self.cfg, auto_download=False)
        st, t = self.run_seq(v, [(0, None)] * 6)
        self.assertFalse(st.mismatch)
        st, t = self.run_seq(v, [(1, None)] * 4, t)
        self.assertTrue(st.mismatch)
        # the original candidate returns: clears again and B was never added to the gallery
        v.reset_recent()
        st, _ = self.run_seq(v, [(0, None)] * 4, t)
        self.assertFalse(st.mismatch)

    def test_id_photo_check(self):
        v = self.Verifier(self.cfg, auto_download=False)
        self.run_seq(v, [(0, None)] * 6)
        same, _ = self.seat(0, "jpeg")
        other, _ = self.seat(1)
        self.assertTrue(v.check_id_image(same).match)
        self.assertFalse(v.check_id_image(other).match)
        blank = np.full((300, 400, 3), 200, np.uint8)
        self.assertIsNone(v.check_id_image(blank).match)

    def test_id_held_up_next_to_live_face(self):
        """Live frame with the candidate (A) holding up an ID showing person B: the live
        face must be excluded so the ID face is compared."""
        v = self.Verifier(self.cfg, auto_download=False)
        self.run_seq(v, [(0, None)] * 6)
        frame, live_box = self.seat(0)
        x1, y1, x2, y2 = [int(c) for c in self.boxes[1]]
        id_face = cv2.resize(self.img[y1 - 20 : y2 + 20, x1 - 20 : x2 + 20], (130, 160))
        frame[480:640, 950:1080] = id_face
        res = v.check_id_image(frame, exclude_box=live_box)
        self.assertFalse(res.match)


if __name__ == "__main__":
    unittest.main()
