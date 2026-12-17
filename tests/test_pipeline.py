"""Tests for calibration, object policy, behaviour rules and the full pipeline.

* Calibration tests use synthetic measurements with known ground truth for camera
  placement, seating position and distance.
* Behaviour tests cover alert debouncing and session metrics.
* Integration tests run the real MediaPipe and YOLO models on sample photos shipped with
  ultralytics, and are skipped if the models or images are unavailable.
"""

import json
import os
import tempfile
import unittest

import numpy as np

from analytics.behavior_engine import BehaviorEngine, DebouncedCondition
from analytics.calibration import CALIBRATED, AdaptiveCalibrator, CalibratedObservation
from analytics.object_monitor import ObjectMonitor
from analytics.reporter import InterviewReporter
from config import SystemConfig, default_config
from detectors.face_gaze_estimator import FaceGazeResult, GazeEstimate, HeadPose
from detectors.pose_estimator import PoseEstimator, PoseResult
from detectors.runtime import (
    angles_to_direction,
    camera_rotation_towards,
    direction_to_angles,
    focal_length_px,
    pixel_ray,
)
from detectors.yolo_detector import (
    DetectionItem,
    YOLODetector,
    YOLOResult,
    merge_detections,
    normalise_label,
)
from pipeline.interview_pipeline import InterviewPipeline

FPS = 15.0


def synth_face(
    position, target=None, extra_yaw=0.0, extra_pitch=0.0, iod_px=80.0, eye_yaw=0.0, eye_pitch=0.0, frame=(1280, 720)
) -> FaceGazeResult:
    """A face at `position` (cm, camera frame) whose head points at `target` (+ extra)."""
    p = np.asarray(position, dtype=float)
    t = np.zeros(3) if target is None else np.asarray(target, dtype=float)
    yaw, pitch = direction_to_angles(t - p)
    w, h = frame
    f = focal_length_px(h, 63.0)
    cx = w / 2 + p[0] / -p[2] * f
    cy = h / 2 - p[1] / -p[2] * f
    half = iod_px
    return FaceGazeResult(
        face_detected=True,
        num_faces=1,
        head_pose=HeadPose(yaw=yaw + extra_yaw, pitch=pitch + extra_pitch, roll=0.0),
        gaze=GazeEstimate(eye_yaw=eye_yaw, eye_pitch=eye_pitch),
        position_cm=p,
        distance_cm=float(np.linalg.norm(p)),
        iod_px=iod_px,
        face_bbox=(cx - half, cy - half, cx + half, cy + half),
        frame_size=frame,
        detection_mode="near",
    )


def run_calibrator(cal, faces, t0=0.0, pose=None):
    pose = pose or PoseResult(pose_detected=True)
    obs, t = None, t0
    for face in faces:
        obs = cal.update(face, pose, t)
        t += 1.0 / FPS
    return obs, t


class TestGeometry(unittest.TestCase):
    def test_angle_round_trip(self):
        for yaw, pitch in [(0, 0), (30, -10), (-45, 20), (10, 35)]:
            y, p = direction_to_angles(angles_to_direction(yaw, pitch))
            self.assertAlmostEqual(y, yaw, places=6)
            self.assertAlmostEqual(p, pitch, places=6)

    def test_camera_rotation_aims_axis(self):
        f = focal_length_px(720, 63.0)
        ray = pixel_ray(200, 100, 1280, 720, f)
        R = camera_rotation_towards(ray)
        np.testing.assert_allclose(R @ np.array([0, 0, -1.0]), ray, atol=1e-9)
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-9)


class TestAdaptiveCalibration(unittest.TestCase):
    def setUp(self):
        self.cfg = default_config()
        self.cal = AdaptiveCalibrator(self.cfg.calibration, self.cfg.thresholds)

    def calibrate(self, position, screen, seconds=3.5):
        faces = [synth_face(position, screen) for _ in range(int(seconds * FPS))]
        obs, t = run_calibrator(self.cal, faces)
        self.assertEqual(obs.status, CALIBRATED)
        return t

    def test_side_mounted_camera_is_not_looking_away(self):
        """Camera 40 cm to the side of the screen: ~34 deg off-axis, a constant false
        'looking away' for any fixed camera-relative threshold."""
        screen = (-40.0, -10.0, 0.0)
        t = self.calibrate((0, 0, -60), screen)
        self.assertEqual(self.cal.summary().model, "geometric")
        obs, _ = run_calibrator(self.cal, [synth_face((0, 0, -60), screen)] * 10, t0=t)
        self.assertTrue(obs.is_looking_at_screen)
        self.assertTrue(obs.is_facing_screen)
        self.assertLess(abs(obs.gaze_yaw_dev), 1.0)
        # Report knows where the camera is: to the image-right of the screen direction
        self.assertGreater(self.cal.summary().camera_offset_yaw_deg, 25)

    def test_looking_at_the_camera_instead_of_screen_is_flagged(self):
        screen = (-40.0, -10.0, 0.0)
        t = self.calibrate((0, 0, -60), screen)
        obs, _ = run_calibrator(self.cal, [synth_face((0, 0, -60), (0, 0, 0))] * 5, t0=t)
        self.assertFalse(obs.is_looking_at_screen)
        self.assertEqual(obs.gaze_direction, "RIGHT")

    def test_moving_seat_and_distance_is_compensated(self):
        """Laptop: camera 15 cm above screen centre. Candidate leans back, then shifts
        sideways: still attentive, no recalibration needed."""
        screen = (0.0, -15.0, 0.0)
        t = self.calibrate((0, 0, -55), screen)
        for pos in [(0, 0, -100), (25, 5, -70), (-30, -5, -120), (0, 10, -40)]:
            obs, t = run_calibrator(self.cal, [synth_face(pos, screen, iod_px=60)] * 5, t0=t)
            self.assertTrue(
                obs.is_looking_at_screen, f"position {pos}: dev {obs.gaze_yaw_dev:.1f}/{obs.gaze_pitch_dev:.1f}"
            )
            self.assertLess(abs(obs.gaze_yaw_dev), 2.0)
            self.assertLess(abs(obs.gaze_pitch_dev), 2.0)
        self.assertEqual(len(self.cal.events), 1)  # only the initial calibration

    def test_real_look_aways_detected_after_moving(self):
        screen = (0.0, -15.0, 0.0)
        t = self.calibrate((0, 0, -55), screen)
        pos = (20, 0, -90)
        obs, t = run_calibrator(self.cal, [synth_face(pos, screen, extra_yaw=40)] * 8, t0=t)
        self.assertFalse(obs.is_looking_at_screen)
        obs, t = run_calibrator(self.cal, [synth_face(pos, screen, extra_pitch=-35)] * 8, t0=t)
        self.assertFalse(obs.is_looking_at_screen)
        self.assertEqual(obs.gaze_direction, "DOWN")

    def test_eyes_compensating_a_turned_head(self):
        """Head turned 20 deg but eyes rotated back 20 deg: still looking at the screen."""
        screen = (0.0, -10.0, 0.0)
        t = self.calibrate((0, 0, -60), screen)
        obs, _ = run_calibrator(self.cal, [synth_face((0, 0, -60), screen, extra_yaw=20, eye_yaw=-20)] * 8, t0=t)
        self.assertTrue(obs.is_looking_at_screen)
        self.assertTrue(obs.is_facing_screen)

    def test_far_face_relies_on_head_pose_and_widens_thresholds(self):
        screen = (0.0, -10.0, 0.0)
        t = self.calibrate((0, 0, -60), screen)
        # Very small face: eye signal (noisy, here an absurd 30 deg) must be ignored
        obs, _ = run_calibrator(self.cal, [synth_face((0, 0, -250), screen, iod_px=15, eye_yaw=30)] * 8, t0=t)
        self.assertEqual(obs.eye_reliability, 0.0)
        self.assertGreater(obs.threshold_scale, 1.0)
        self.assertTrue(obs.is_looking_at_screen)

    def test_angular_fallback_recalibrates_on_big_distance_change(self):
        """No 3D position available -> angular baseline; big setup change -> auto recalibration."""
        faces = []
        for _ in range(int(3.5 * FPS)):
            f = synth_face((0, 0, -60), (0, -10, 0))
            f.position_cm = None
            faces.append(f)
        obs, t = run_calibrator(self.cal, faces)
        self.assertEqual(self.cal.summary().model, "angular")
        far = synth_face((0, 0, -60), (0, -10, 0), iod_px=40)  # face half the size
        far.position_cm = None
        obs, t = run_calibrator(self.cal, [far] * int(3 * FPS), t0=t)
        self.assertTrue(any("distance changed" in e.reason for e in self.cal.events))

    def test_long_eye_closure_looking_down_is_not_masked(self):
        """Drooping lids while reading notes must not freeze the eye-gaze at 'on screen'."""
        screen = (0.0, -10.0, 0.0)
        t = self.calibrate((0, 0, -60), screen)
        frames = []
        for _ in range(int(1.5 * FPS)):
            f = synth_face((0, 0, -60), screen, extra_pitch=-12, eye_pitch=-25)
            f.eyes_closed = True
            frames.append(f)
        obs, _ = run_calibrator(self.cal, frames, t0=t)
        self.assertFalse(obs.is_looking_at_screen)
        self.assertEqual(obs.gaze_direction, "DOWN")

    def test_waits_for_face_and_does_not_judge_while_calibrating(self):
        obs = self.cal.update(FaceGazeResult(), PoseResult(), 0.0)
        self.assertIsNone(obs.is_looking_at_screen)
        obs = self.cal.update(synth_face((0, 0, -60)), PoseResult(), 0.1)
        self.assertEqual(obs.status, "CALIBRATING")
        self.assertIsNone(obs.is_looking_at_screen)

    def test_manual_recalibration(self):
        t = self.calibrate((0, 0, -60), (0, -10, 0))
        self.cal.request_recalibration("camera moved", t)
        self.assertFalse(self.cal.is_calibrated)
        self.calibrate((0, 0, -60), (30, -10, 0))
        self.assertTrue(self.cal.is_calibrated)


def eyes(face, look_down=0.1, blink=0.1, closed=False, ear=0.30):
    face.look_down, face.blink_score, face.eyes_closed, face.avg_ear = look_down, blink, closed, ear
    return face


class TestEyesDown(unittest.TestCase):
    """Eyes lowered to a phone/notes while the head stays pointed at the screen."""

    def setUp(self):
        self.cfg = default_config()
        self.cal = AdaptiveCalibrator(self.cfg.calibration, self.cfg.thresholds)
        self.pos, self.screen = (0, 0, -40), (0, -12, 0)  # sitting close, camera above screen
        faces = [eyes(synth_face(self.pos, self.screen)) for _ in range(int(3.5 * FPS))]
        _, self.t = run_calibrator(self.cal, faces)
        self.assertTrue(self.cal.is_calibrated)

    def run_eyes(self, seconds, **kw):
        obs_all = []
        for _ in range(int(seconds * FPS)):
            obs_all.append(
                self.cal.update(eyes(synth_face(self.pos, self.screen), **kw), PoseResult(pose_detected=True), self.t)
            )
            self.t += 1 / FPS
        return obs_all

    def test_eyes_down_with_head_still_is_flagged(self):
        obs = self.run_eyes(2.0, look_down=0.55)
        self.assertTrue(obs[-1].eyes_down)
        self.assertFalse(obs[-1].is_looking_at_screen)
        self.assertEqual(obs[-1].gaze_direction, "DOWN")

    def test_lowered_lids_with_some_look_down_is_flagged(self):
        obs = self.run_eyes(2.0, look_down=0.3, blink=0.35)
        self.assertTrue(obs[-1].eyes_down)

    def test_eyes_looking_almost_shut_from_above_is_flagged(self):
        obs = self.run_eyes(2.0, look_down=0.2, blink=0.8, closed=True)
        self.assertTrue(obs[-1].eyes_down)

    def test_narrowed_eyes_with_some_look_down_is_flagged(self):
        obs = self.run_eyes(2.0, look_down=0.22, ear=0.21)  # lids follow the eyes down
        self.assertTrue(obs[-1].eyes_down)

    def test_smiling_is_not_eyes_down(self):
        obs = self.run_eyes(3.0, look_down=0.1, blink=0.3, ear=0.2)  # cheeks narrow the eyes
        self.assertFalse(any(o.eyes_down for o in obs))

    def test_blink_is_not_eyes_down(self):
        self.run_eyes(1.0)
        obs = self.run_eyes(0.27, look_down=0.5, blink=0.9, closed=True)  # 4 frames
        obs += self.run_eyes(1.0)
        self.assertFalse(any(o.eyes_down for o in obs))

    def test_reading_the_screen_is_not_eyes_down(self):
        obs = self.run_eyes(5.0, look_down=0.25, blink=0.15)  # lower part of the screen
        self.assertFalse(any(o.eyes_down for o in obs))
        self.assertTrue(obs[-1].is_looking_at_screen)

    def test_long_slightly_low_gaze_does_not_drift_the_baseline(self):
        """Minutes of gaze just inside the on-screen band (e.g. half-reading a phone held
        low) must not slowly make looking down 'normal'."""
        for _ in range(int(240 * FPS)):  # 4 minutes, head tipped 8.5 deg down (inside the band)
            self.cal.update(
                eyes(synth_face(self.pos, self.screen, extra_pitch=-8.5)), PoseResult(pose_detected=True), self.t
            )
            self.t += 1 / FPS
        for _ in range(int(1 * FPS)):  # now a real look down, held for 1 s
            obs = self.cal.update(
                eyes(synth_face(self.pos, self.screen, extra_pitch=-29)), PoseResult(pose_detected=True), self.t
            )
            self.t += 1 / FPS
        self.assertFalse(obs.is_looking_at_screen)
        drift = abs(self.cal._baseline.gaze_bias[1] - self.cal._baseline.gaze_bias0[1])
        self.assertLessEqual(drift, self.cfg.calibration.max_adaptation_drift_deg + 1e-6)

    def test_auto_recalibration_while_reading_phone_is_rejected(self):
        phone = (0, -45, -25)  # in the lap, below the screen
        self.cal.request_recalibration("auto: seat changed", self.t, automatic=True)
        for _ in range(int(11 * FPS)):
            self.cal.update(eyes(synth_face(self.pos, phone)), PoseResult(pose_detected=True), self.t)
            self.t += 1 / FPS
        self.assertTrue(self.cal.is_calibrated)  # old calibration restored
        obs = self.cal.update(eyes(synth_face(self.pos, phone)), PoseResult(pose_detected=True), self.t)
        self.assertFalse(obs.is_looking_at_screen)
        self.assertIn("rejected", self.cal.events[-1].reason)

    def test_manual_recalibration_is_always_accepted(self):
        new_screen = (0, -45, -25)
        self.cal.request_recalibration("manual request (key 'c')", self.t)
        for _ in range(int(4 * FPS)):
            self.cal.update(eyes(synth_face(self.pos, new_screen)), PoseResult(pose_detected=True), self.t)
            self.t += 1 / FPS
        obs = self.cal.update(eyes(synth_face(self.pos, new_screen)), PoseResult(pose_detected=True), self.t)
        self.assertTrue(obs.is_looking_at_screen)


class TestPosture(unittest.TestCase):
    def setUp(self):
        self.cfg = default_config()
        self.est = PoseEstimator(self.cfg.pose, self.cfg.thresholds, mock=True)

    def _pts(self, scale, drop=0.6, cx=640, cy=500):
        pts = np.zeros((33, 2))
        vis = np.ones(33)
        half = 150 * scale
        pts[11] = [cx + half, cy]
        pts[12] = [cx - half, cy]
        pts[0] = [cx, cy - drop * 2 * half]
        for i, dx in ((2, 20), (5, -20), (7, 45), (8, -45)):
            pts[i] = [cx + dx * scale, pts[0][1] - 10 * scale]
        return pts, vis

    def test_head_drop_ratio_is_scale_invariant(self):
        near = self.est.analyse_landmarks(*self._pts(1.0), 1280, 720)
        far = self.est.analyse_landmarks(*self._pts(0.5), 1280, 720)
        self.assertAlmostEqual(near.head_drop_ratio, far.head_drop_ratio, places=6)
        self.assertIsNotNone(near.head_region)

    def test_slouch_relative_to_baseline_and_unknown_when_close(self):
        cal = AdaptiveCalibrator(self.cfg.calibration, self.cfg.thresholds)
        upright = self.est.analyse_landmarks(*self._pts(1.0, drop=0.6), 1280, 720)
        t = 0.0
        for _ in range(int(3.5 * FPS)):
            cal.update(synth_face((0, 0, -60)), upright, t)
            t += 1 / FPS
        # Leaning back (smaller) with the same posture: still NORMAL
        leaned_back = self.est.analyse_landmarks(*self._pts(0.6, drop=0.6), 1280, 720)
        obs = cal.update(synth_face((0, 0, -90)), leaned_back, t)
        self.assertEqual(obs.posture_status, "NORMAL")
        # Head dropped towards shoulders: SLOUCHING
        slouched = self.est.analyse_landmarks(*self._pts(1.0, drop=0.35), 1280, 720)
        obs = cal.update(synth_face((0, 0, -60)), slouched, t + 0.1)
        self.assertEqual(obs.posture_status, "SLOUCHING")
        # Shoulders out of shot (sitting close): UNKNOWN, not penalised
        pts, vis = self._pts(1.0)
        vis[11] = vis[12] = 0.1
        obs = cal.update(synth_face((0, 0, -35)), self.est.analyse_landmarks(pts, vis, 1280, 720), t + 0.2)
        self.assertEqual(obs.posture_status, "UNKNOWN")
        self.assertTrue(obs.is_upright)


class TestYOLOSummary(unittest.TestCase):
    def setUp(self):
        cfg = default_config()
        self.det = YOLODetector(cfg.yolo, cfg.hardware, mock=True)

    def test_candidate_chosen_by_head_hint_and_background_ignored(self):
        cand = DetectionItem(0, "person", 0.9, (500, 100, 800, 700))
        big_other = DetectionItem(0, "person", 0.9, (0, 0, 480, 720))
        tiny = DetectionItem(0, "person", 0.9, (1200, 10, 1210, 30))
        res = self.det.summarize([big_other, cand, tiny], [], 1280, 720, candidate_hint=(650, 200))
        self.assertEqual(res.candidate_bbox, cand.bbox_xyxy)
        self.assertEqual(res.total_people_count, 2)  # tiny background blip ignored


class TestPeopleOnScreens(unittest.TestCase):
    def test_person_shown_on_a_laptop_is_not_an_extra_person(self):
        cfg = default_config()
        det = YOLODetector(cfg.yolo, cfg.hardware, mock=True)
        cand = DetectionItem(0, "person", 0.9, (400, 50, 900, 720))
        laptop = DetectionItem(63, "laptop", 0.8, (950, 300, 1250, 560))
        on_screen = DetectionItem(0, "person", 0.8, (1000, 320, 1180, 540))  # video-call preview
        real = DetectionItem(0, "person", 0.8, (20, 100, 300, 720))
        self.assertEqual(det.summarize([cand, on_screen], [laptop], 1280, 720, (650, 200)).total_people_count, 1)
        self.assertEqual(det.summarize([cand, on_screen, real], [laptop], 1280, 720, (650, 200)).total_people_count, 2)


class TestBehaviorEngine(unittest.TestCase):
    def setUp(self):
        self.cfg = default_config()

    def test_debounced_condition(self):
        c = DebouncedCondition(on_seconds=1.0, off_seconds=0.5)
        self.assertFalse(c.update(True, 0.0))
        self.assertFalse(c.update(True, 0.9))
        self.assertTrue(c.update(True, 1.0))
        self.assertEqual(c.onset, 0.0)
        self.assertTrue(c.update(False, 1.2))  # brief dropout does not release
        self.assertTrue(c.update(True, 1.3))
        self.assertTrue(c.update(False, 1.4))
        self.assertFalse(c.update(False, 1.95))

    def test_single_frame_flicker_does_not_alert(self):
        engine = BehaviorEngine(self.cfg.analytics, self.cfg.thresholds)
        face = synth_face((0, 0, -60))
        pose = PoseResult(pose_detected=True)
        phone = [DetectionItem(67, "cell phone", 0.8, (10, 10, 50, 50))]
        t = 0.0
        for i in range(60):
            yolo = YOLOResult(total_people_count=2 if i == 10 else 1, objects=phone if i == 20 else [])
            a = engine.process_frame(yolo, face, pose, t)
            self.assertEqual(a.active_alerts, [])
            t += 1 / FPS
        m = engine.compile_session_metrics()
        self.assertEqual(len(m.alerts), 0)
        self.assertEqual(m.integrity_risk_level, "LOW")

    def test_sustained_events_alert_with_correct_timing(self):
        engine = BehaviorEngine(self.cfg.analytics, self.cfg.thresholds)
        face, pose = synth_face((0, 0, -60)), PoseResult(pose_detected=True)
        phone = [DetectionItem(67, "cell phone", 0.8, (10, 10, 50, 50))]
        t, labels = 0.0, set()
        for i in range(90):  # phone visible from 2.0s to 4.0s
            on = 30 <= i < 60
            a = engine.process_frame(YOLOResult(total_people_count=1, objects=phone if on else []), face, pose, t)
            labels.update(a.active_alerts)
            t += 1 / FPS
        self.assertIn("PHONE", labels)
        m = engine.compile_session_metrics()
        self.assertEqual(len(m.alerts), 1)
        self.assertAlmostEqual(m.alerts[0].start_timestamp, 2.0, delta=0.1)
        self.assertAlmostEqual(m.phone_detection_duration_seconds, 2.0, delta=0.15)
        self.assertEqual(m.integrity_risk_level, "MODERATE")

    def test_absence_alert(self):
        engine = BehaviorEngine(self.cfg.analytics, self.cfg.thresholds)
        t, labels = 0.0, set()
        for _ in range(int(3 * FPS)):
            a = engine.process_frame(YOLOResult(), FaceGazeResult(), PoseResult(), t)
            labels.update(a.active_alerts)
            t += 1 / FPS
        self.assertIn("CANDIDATE ABSENT", labels)
        self.assertEqual(engine.compile_session_metrics().candidate_presence_percentage, 0.0)


def det(label, box, conf=0.8):
    return DetectionItem(0, label, conf, box)


class TestObjectMonitor(unittest.TestCase):
    def setUp(self):
        self.cfg = default_config()
        self.mon = ObjectMonitor(self.cfg.objects)

    def run_frames(self, seconds, objects, t0, hands=()):
        sig, t = None, t0
        for _ in range(int(seconds * FPS)):
            sig = self.mon.update(objects, t, hands)
            t += 1 / FPS
        return sig, t

    def test_bookshelf_in_room_is_environment_not_alert(self):
        shelf = [det("book", (1000, 100, 1060, 180)), det("book", (1070, 100, 1120, 180))]
        sig, t = self.run_frames(10, shelf, 0.0)
        self.assertEqual(sig.active, {})
        env = {e.label: e.count for e in self.mon.environment_summary()}
        self.assertEqual(env.get("book"), 2)

    def test_environment_book_picked_up_alerts(self):
        sig, t = self.run_frames(7, [det("book", (1000, 100, 1060, 180))], 0.0)
        self.assertEqual(sig.active, {})
        for k in range(1, 16):  # picked up and carried towards the desk over one second
            sig = self.mon.update([det("book", (1000 - 20 * k, 100 + 13 * k, 1060 - 20 * k, 180 + 13 * k))], t)
            t += 1 / FPS
        self.assertIn("REFERENCE_MATERIAL", sig.active)
        self.assertIn("picked up", sig.active["REFERENCE_MATERIAL"])

    def test_environment_object_in_hand_alerts(self):
        book = [det("book", (600, 400, 700, 500))]
        sig, t = self.run_frames(7, book, 0.0)
        sig, t = self.run_frames(0.5, book, t, hands=[(650, 520)])
        self.assertIn("REFERENCE_MATERIAL", sig.active)

    def test_new_object_after_scan_alerts(self):
        sig, t = self.run_frames(7, [], 0.0)
        sig, t = self.run_frames(0.5, [det("earbuds", (620, 200, 640, 220))], t)
        self.assertIn("AUDIO_DEVICE", sig.active)
        sig, t = self.run_frames(0.5, [det("smartwatch", (500, 500, 540, 540))], t)
        self.assertIn("ELECTRONIC_DEVICE", sig.active)

    def test_phone_always_alerts_even_during_scan(self):
        sig, _ = self.run_frames(1, [det("cell phone", (500, 500, 540, 580))], 0.0)
        self.assertIn("PHONE_DETECTED", sig.active)

    def test_allowed_headphones_only_noted(self):
        sig, t = self.run_frames(7, [], 0.0)
        sig, t = self.run_frames(2, [det("headphones", (560, 80, 720, 200))], t)
        self.assertEqual(sig.active, {})
        self.assertIn("headphones", [e.label for e in self.mon.environment_summary()])

    def test_flickering_room_object_is_not_new(self):
        shelf = [det("book", (1000, 100, 1060, 180))]
        _, t = self.run_frames(7, shelf, 0.0)
        _, t = self.run_frames(4, [], t)  # detector loses it for longer than the track timeout
        sig, t = self.run_frames(2, shelf, t)  # ...and finds it again
        self.assertEqual(sig.active, {})

    def test_late_background_material_outside_reach_is_ignored(self):
        cand = (500, 100, 780, 720)
        _, t = 0.0, 0.0
        for _ in range(int(7 * FPS)):
            self.mon.update([], t, candidate_box=cand, frame_height=720)
            t += 1 / FPS
        far = [det("book", (1150, 50, 1200, 120))]
        near = [det("notebook", (560, 600, 680, 680))]
        for _ in range(10):
            sig = self.mon.update(far, t, candidate_box=cand, frame_height=720)
            t += 1 / FPS
        self.assertEqual(sig.active, {})
        for _ in range(10):
            sig = self.mon.update(near, t, candidate_box=cand, frame_height=720)
            t += 1 / FPS
        self.assertIn("REFERENCE_MATERIAL", sig.active)

    def test_borderline_shelf_book_is_still_environment(self):
        """A shelf book scoring just under the threshold during the room scan, and just
        over it later, is the same room object - not something that 'appeared'."""
        weak = [DetectionItem(0, "book", 0.27, (1045, 215, 1106, 270), weak=True)]
        strong = [det("book", (1045, 215, 1106, 270), 0.31)]
        _, t = self.run_frames(7, weak, 0.0)
        sig, t = self.run_frames(5, strong, t)
        self.assertEqual(sig.active, {})

    def test_weak_detections_never_alert(self):
        _, t = self.run_frames(7, [], 0.0)
        weak_phone = [DetectionItem(0, "cell phone", 0.2, (600, 400, 660, 520), weak=True)]
        weak_book = [DetectionItem(0, "book", 0.2, (500, 500, 600, 600), weak=True)]
        sig, t = self.run_frames(3, weak_phone + weak_book, t)
        self.assertEqual(sig.active, {})
        self.assertEqual(self.mon.tracks, [])

    def test_open_mouth_is_not_a_phone(self):
        face = (650, 300, 800, 500)
        mouth = det("cell phone", (690, 440, 730, 490), 0.28)
        held = det("cell phone", (820, 380, 880, 500), 0.28)  # held beside the face
        sure = det("cell phone", (690, 420, 740, 495), 0.7)  # confidently a phone, in front of face
        kept = self.mon.drop_face_false_phones([mouth, held, sure], face)
        self.assertEqual(kept, [held, sure])
        # A wide-open jaw below the tracked face box is still the mouth.
        face2 = (622, 314, 764, 462)
        jaw = det("cell phone", (687, 441, 725, 486), 0.3)
        chest = det("cell phone", (697, 467, 777, 626), 0.37)  # a real phone held low
        self.assertEqual(self.mon.drop_face_false_phones([jaw, chest], face2), [chest])

    def test_phone_also_called_book_is_one_object(self):
        phone = det("cell phone", (700, 470, 768, 620), 0.6)
        as_book = det("book", (698, 468, 770, 622), 0.3)
        real_book = det("book", (200, 500, 330, 600), 0.6)
        self.assertEqual(self.mon.resolve_phone_overlaps([phone, as_book, real_book]), [phone, real_book])

    def test_phone_and_book_seen_on_different_frames_is_one_alert(self):
        _, t = self.run_frames(7, [], 0.0)
        for i in range(20):
            objs = [det("cell phone", (700, 470, 768, 620), 0.6)] if i % 2 else [det("book", (698, 466, 770, 622), 0.4)]
            sig = self.mon.update(objs, t)
            t += 1 / FPS
        self.assertIn("PHONE_DETECTED", sig.active)
        self.assertNotIn("REFERENCE_MATERIAL", sig.active)

    def test_phone_needs_two_sightings(self):
        _, t = self.run_frames(7, [], 0.0)
        sig = self.mon.update([det("cell phone", (600, 400, 660, 520), 0.3)], t)
        self.assertEqual(sig.active, {})
        sig = self.mon.update([det("cell phone", (602, 401, 661, 522), 0.3)], t + 0.15)
        self.assertIn("PHONE_DETECTED", sig.active)

    def test_single_false_positive_ignored(self):
        _, t = self.run_frames(7, [], 0.0)
        sig = self.mon.update([det("notebook", (100, 100, 150, 150))], t)
        self.assertNotIn("REFERENCE_MATERIAL", sig.active)


class TestDetectorHelpers(unittest.TestCase):
    def test_label_normalisation_and_cross_pass_merge(self):
        self.assertEqual(normalise_label("tv"), "monitor")
        self.assertEqual(normalise_label("computer monitor"), "monitor")
        merged = merge_detections(
            [
                det("cell phone", (0, 0, 10, 20), 0.5),
                det("cell phone", (1, 1, 11, 21), 0.9),
                det("book", (0, 0, 10, 20), 0.6),
            ]
        )
        self.assertEqual(len(merged), 2)
        self.assertEqual(max(m.confidence for m in merged if m.class_name == "cell phone"), 0.9)


class TestHandCues(unittest.TestCase):
    def setUp(self):
        self.est = PoseEstimator(default_config().pose, default_config().thresholds, mock=True)

    def pose_with_hand(self, hand, scale=1.0):
        pts, vis = np.zeros((33, 2)), np.ones(33)
        c = np.array([640.0, 300.0])
        layout = {
            0: (0, 0),
            2: (15, -8),
            5: (-15, -8),
            7: (40, 0),
            8: (-40, 0),
            9: (8, 25),
            10: (-8, 25),
            11: (110, 120),
            12: (-110, 120),
            15: (150, 300),
            16: (-150, 300),
            19: (155, 320),
            20: (-155, 320),
        }
        for i, (dx, dy) in layout.items():
            pts[i] = c + np.array([dx, dy]) * scale
        pts[15] = pts[19] = c + np.array(hand) * scale
        return self.est.analyse_landmarks(pts, vis, 1280, 720)

    def test_hand_at_ear_and_mouth(self):
        self.assertTrue(self.pose_with_hand((45, 5)).hand_at_ear)
        self.assertTrue(self.pose_with_hand((5, 28)).hand_at_mouth)
        resting = self.pose_with_hand((150, 300))
        self.assertFalse(resting.hand_at_ear or resting.hand_at_mouth)

    def test_hand_cues_scale_invariant(self):
        self.assertTrue(self.pose_with_hand((45, 5), scale=0.4).hand_at_ear)
        self.assertFalse(self.pose_with_hand((150, 300), scale=0.4).hand_at_ear)


def obs(looking=True, direction="CENTER"):
    return CalibratedObservation(
        status="CALIBRATED",
        face_present=True,
        progress=1.0,
        is_facing_screen=looking,
        is_looking_at_screen=looking,
        gaze_direction=direction,
    )


class TestBehaviourSignals(unittest.TestCase):
    def setUp(self):
        self.cfg = default_config()
        self.engine = BehaviorEngine(self.cfg.analytics, self.cfg.thresholds, self.cfg.signals)
        self.face = synth_face((0, 0, -60))
        self.pose = PoseResult(pose_detected=True)
        self.yolo = YOLOResult(total_people_count=1)
        self.t = 0.0
        self.labels = set()

    def step(self, seconds, calib=None, face=None, pose=None, blocked=False, jaw=None):
        for k in range(int(seconds * FPS)):
            f = face or self.face
            if jaw is not None:
                f.mouth_open = jaw(k)
            a = self.engine.process_frame(
                self.yolo, f, pose or self.pose, self.t, calib=calib or obs(), camera_blocked=blocked
            )
            self.labels.update(a.active_alerts)
            self.t += 1 / FPS

    def test_repeated_glances_to_one_side(self):
        for _ in range(4):
            self.step(1.2, calib=obs(False, "RIGHT"))  # short glances, never "prolonged"
            self.step(2.0)
        self.assertIn("REPEATED GLANCES", self.labels)
        self.assertNotIn("LOOKING AWAY", self.labels)
        m = self.engine.compile_session_metrics()
        ev = [a for a in m.alerts if a.alert_type == "REPEATED_GLANCES"][0]
        self.assertIn("right", ev.description)

    def test_occasional_glances_are_fine(self):
        for _ in range(2):
            self.step(1.2, calib=obs(False, "LEFT"))
            self.step(4.0)
        self.assertNotIn("REPEATED GLANCES", self.labels)

    def test_talking_while_looking_away(self):
        self.step(3.0, calib=obs(False, "LEFT"), jaw=lambda k: 0.3 if (k // 3) % 2 else 0.02)
        self.assertIn("TALKING OFF-SCREEN", self.labels)

    def test_talking_to_the_screen_is_fine(self):
        self.step(4.0, jaw=lambda k: 0.3 if (k // 3) % 2 else 0.02)
        self.assertNotIn("TALKING OFF-SCREEN", self.labels)

    def test_hand_at_ear(self):
        self.step(3.0, pose=PoseResult(pose_detected=True, hand_at_ear=True))
        self.assertIn("HAND AT EAR", self.labels)

    def test_face_hidden_is_not_counted_as_looking_away(self):
        self.step(4.0, face=FaceGazeResult(), calib=CalibratedObservation(status="CALIBRATED"))
        self.assertIn("FACE HIDDEN", self.labels)
        self.assertNotIn("LOOKING AWAY", self.labels)

    def test_camera_blocked_replaces_absence(self):
        self.yolo = YOLOResult()
        self.step(
            3.0,
            face=FaceGazeResult(),
            pose=PoseResult(),
            blocked=True,
            calib=CalibratedObservation(status="CALIBRATED"),
        )
        self.assertIn("CAMERA BLOCKED", self.labels)
        self.assertNotIn("CANDIDATE ABSENT", self.labels)

    def test_risk_score_is_explainable(self):
        self.step(3.0, pose=PoseResult(pose_detected=True, hand_at_ear=True))
        self.step(1.0)
        m = self.engine.compile_session_metrics()
        self.assertIn("HAND_AT_EAR", m.risk_breakdown)
        self.assertAlmostEqual(m.risk_score, sum(m.risk_breakdown.values()), places=1)
        self.assertEqual(m.integrity_risk_level, "MODERATE")


class TestCameraBlocked(unittest.TestCase):
    def test_frame_check(self):
        cfg = SystemConfig(mock_detectors=True)
        pipe = InterviewPipeline(cfg)
        self.assertTrue(pipe.is_camera_blocked(np.zeros((480, 640, 3), np.uint8)))
        self.assertTrue(pipe.is_camera_blocked(np.full((480, 640, 3), (60, 80, 200), np.uint8)))  # finger
        rng = np.random.default_rng(0)
        room = np.kron(rng.integers(40, 220, (12, 16, 3), dtype=np.uint8), np.ones((40, 40, 1), np.uint8))
        self.assertFalse(pipe.is_camera_blocked(room))
        gradient = np.tile(np.linspace(60, 200, 640, dtype=np.uint8)[None, :, None], (480, 1, 3))
        self.assertFalse(pipe.is_camera_blocked(gradient))  # plain lit wall is not "blocked"


class TestReporter(unittest.TestCase):
    def test_reports_written_and_escaped(self):
        cfg = default_config()
        engine = BehaviorEngine(cfg.analytics, cfg.thresholds)
        face, pose = synth_face((0, 0, -60)), PoseResult(pose_detected=True)
        engine.process_frame(YOLOResult(total_people_count=1), face, pose, 100.0)
        engine.process_frame(YOLOResult(total_people_count=1), face, pose, 101.0)
        metrics = engine.compile_session_metrics()
        with tempfile.TemporaryDirectory() as d:
            rep = InterviewReporter(d)
            jp = rep.generate_json_report(metrics, "CAND", "SESS/1")
            hp = rep.generate_html_report(metrics, "<script>alert(1)</script>", "SESS/1")
            self.assertTrue(os.path.dirname(jp) == d and os.path.exists(hp))
            with open(jp, encoding="utf-8") as f:
                data = json.load(f)
            self.assertIn("camera_setup", data)
            self.assertEqual(data["summary_metrics"]["duration_seconds"], 1.0)
            with open(hp, encoding="utf-8") as f:
                self.assertNotIn("<script>alert(1)</script>", f.read())


class TestMockPipeline(unittest.TestCase):
    def test_end_to_end_mock(self):
        cfg = SystemConfig(mock_detectors=True)
        with tempfile.TemporaryDirectory() as d:
            cfg.report_output_dir = d
            with InterviewPipeline(cfg) as pipe:
                frame = np.full((480, 640, 3), 120, dtype=np.uint8)
                for i in range(60):
                    annotated, analysis, raw = pipe.process_frame(frame, timestamp=i / FPS)
                self.assertEqual(annotated.shape, frame.shape)
                self.assertFalse(analysis.calibrating)
                self.assertIn("calibration", raw)
                metrics, jp, hp = pipe.finish_session("C", "S")
                self.assertTrue(os.path.exists(jp) and os.path.exists(hp))
                self.assertTrue(metrics.calibration.calibrated)


# Tests below use the real models and are skipped if they are unavailable.
ASSETS = None
try:
    import ultralytics

    ASSETS = os.path.join(os.path.dirname(ultralytics.__file__), "assets")
except Exception:  # pragma: no cover
    pass


def _models_available():
    cfg = default_config()
    return (
        ASSETS
        and os.path.exists(os.path.join(ASSETS, "zidane.jpg"))
        and os.path.exists(cfg.facemesh.model_path)
        and os.path.exists(cfg.pose.model_path)
    )


@unittest.skipUnless(_models_available(), "MediaPipe models / sample images not available")
class TestRealModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cv2
        from detectors.face_gaze_estimator import FaceGazeEstimator

        cls.cv2 = cv2
        cls.cfg = default_config()
        cls.Estimator = FaceGazeEstimator
        img = cv2.flip(cv2.imread(os.path.join(ASSETS, "zidane.jpg")), 1)
        cls.face_patch = img[60:360, 140:440].copy()  # a real face, ~300 px square

    def _canvas(self, cx, cy=360, scale=1.0):
        cv2 = self.cv2
        patch = self.face_patch
        if scale != 1.0:
            patch = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        canvas = np.full((720, 1280, 3), 110, np.uint8)
        ph, pw = patch.shape[:2]
        x0, y0 = int(cx - pw / 2), int(cy - ph / 2)
        canvas[y0 : y0 + ph, x0 : x0 + pw] = patch
        return canvas

    def test_head_direction_consistent_across_frame_positions(self):
        """The same face image placed anywhere in the frame must report the same head
        direction relative to the camera ray through it (off-centre seating invariance)."""
        f = focal_length_px(720, 63.0)
        rel = []
        for cx in (250, 640, 1030):
            est = self.Estimator(self.cfg.facemesh, self.cfg.thresholds, self.cfg.camera)
            # head_hint plays the role of the pose estimator in the real pipeline
            res = est.estimate(self._canvas(cx), 0.0, head_hint=(cx, 360, 300))
            est.close()
            self.assertTrue(res.face_detected, f"no face at cx={cx}")
            ray_yaw, _ = direction_to_angles(-pixel_ray(cx, 360, 1280, 720, f))
            rel.append(res.head_pose.yaw - ray_yaw)
        self.assertLess(max(rel) - min(rel), 4.0, f"relative yaw varied: {rel}")

    def test_far_face_found_via_zoom(self):
        """At 1/3 size the short-range detector alone misses the face; zooming on the
        person/head region recovers it and reports ~3x the distance."""
        est = self.Estimator(self.cfg.facemesh, self.cfg.thresholds, self.cfg.camera)
        near = est.estimate(self._canvas(640), 0.0, head_hint=(640, 360, 300))
        self.assertTrue(near.face_detected)
        est.close()
        est = self.Estimator(self.cfg.facemesh, self.cfg.thresholds, self.cfg.camera)
        far_frame = self._canvas(640, scale=1 / 3)
        self.assertFalse(est.estimate(far_frame, 0.0).face_detected)
        far = est.estimate(far_frame, 0.1, person_box=(590, 300, 690, 520))
        self.assertTrue(far.face_detected)
        self.assertEqual(far.detection_mode, "far")
        self.assertAlmostEqual(far.distance_cm / near.distance_cm, 3.0, delta=0.6)
        # Next frame: tracked without any hint
        self.assertTrue(est.estimate(far_frame, 0.2).face_detected)
        est.close()

    def test_object_detector_with_open_vocabulary(self):
        cfg = default_config()
        if not os.path.exists(cfg.yolo.open_vocab_model) or not os.path.exists(cfg.yolo.model_name):
            self.skipTest("object models not available")
        cfg.hardware.device = "cpu"
        det_ = YOLODetector(cfg.yolo, cfg.hardware)
        self.assertIsNotNone(det_.vocab_model)
        frame = self.cv2.imread(os.path.join(ASSETS, "bus.jpg"))
        res = None
        for _ in range(4):  # one full cycle of the pass schedule
            res = det_.detect(frame)
        self.assertGreaterEqual(len(res.people), 3)
        self.assertTrue(all(o.class_name != "person" for o in res.objects))

    def test_full_pipeline_on_real_image(self):
        cfg = default_config()
        cfg.hardware.device = "cpu"
        with tempfile.TemporaryDirectory() as d:
            cfg.report_output_dir = d
            with InterviewPipeline(cfg) as pipe:
                frame = self._canvas(640)
                for i in range(int(4 * FPS)):
                    annotated, analysis, raw = pipe.process_frame(frame, timestamp=i / FPS)
                self.assertTrue(raw["face_gaze"].face_detected)
                self.assertFalse(analysis.calibrating)
                self.assertTrue(analysis.is_looking_at_screen)  # static face = calibrated pose
                metrics, _, _ = pipe.finish_session("C", "S")
                self.assertTrue(metrics.calibration.calibrated)


if __name__ == "__main__":
    unittest.main()
