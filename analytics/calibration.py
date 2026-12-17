"""Calibration of gaze and head pose against the candidate's screen.

Head pose and gaze are measured relative to the camera, but candidates look at their
screen, and the camera is rarely at its centre. Judged against the camera, an attentive
candidate would appear to look away for the whole session.

1. Calibration. While the candidate looks at their screen, each frame gives a 3D head
   position P and a gaze direction g. The gaze rays are intersected with the camera plane
   (z = 0), which a webcam shares, or nearly shares, with its screen. Their median is the
   screen point S, in centimetres in camera space.
2. Evaluation. The expected gaze direction is S - P from the current head position, so
   changes in distance or position are compensated without recalibrating.
3. Fallback. When the geometry is degenerate (camera nearly perpendicular to the screen
   plane), angular baselines are used, and a large change in distance or position triggers
   recalibration.
4. Distance. For small faces the eye-gaze term is faded out in favour of head pose,
   thresholds widen and smoothing increases.
5. Drift. Clearly on-screen frames slowly adjust the baselines, within a fixed limit, to
   follow posture changes or a sagging laptop lid.
"""

import logging
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple

import numpy as np

from config import CalibrationConfig, ThresholdsConfig
from detectors.face_gaze_estimator import FaceGazeResult
from detectors.pose_estimator import PoseResult
from detectors.runtime import angles_to_direction, direction_to_angles, wrap_angle_deg

logger = logging.getLogger(__name__)

BLINK_HOLD_SECONDS = 0.4

WAITING = "WAITING_FOR_FACE"
CALIBRATING = "CALIBRATING"
CALIBRATED = "CALIBRATED"


@dataclass
class _Sample:
    t: float
    position: Optional[np.ndarray]
    head_yaw: float
    head_pitch: float
    eye_yaw: float
    eye_pitch: float
    roll: float
    eye_weight: float
    iod_frac: float  # face size as a fraction of frame width
    center: Tuple[float, float]  # face centre, normalised 0..1
    look_down: float = 0.0  # raw eyeLookDown blendshape
    blink: float = 0.0  # raw eyeBlink blendshape (lid lowering)
    ear: float = 0.0  # eye opening from the eyelid landmarks


@dataclass
class CalibrationEvent:
    timestamp: float
    reason: str


@dataclass
class CalibratedObservation:
    status: str = WAITING
    progress: float = 0.0
    message: str = ""
    face_present: bool = False
    # Deviation from the screen direction in degrees; positive yaw is image-right, positive
    # pitch is up.
    head_yaw_dev: float = 0.0
    head_pitch_dev: float = 0.0
    head_roll_dev: float = 0.0
    gaze_yaw_dev: float = 0.0
    gaze_pitch_dev: float = 0.0
    # None while the frame cannot be judged (calibrating or no face).
    is_facing_screen: Optional[bool] = None
    is_looking_at_screen: Optional[bool] = None
    gaze_direction: str = "CENTER"
    posture_status: str = "UNKNOWN"
    is_upright: bool = True
    is_slouching: bool = False
    eye_reliability: float = 1.0
    threshold_scale: float = 1.0
    distance_cm: float = 0.0
    model: Optional[str] = None  # "geometric" or "angular"
    eyes_down: bool = False  # eyes lowered while the head may stay level
    eye_metrics: Optional[Tuple[float, float, float]] = None  # eyeLookDown rise, lid rise, open ratio
    recalibration_reason: Optional[str] = None


@dataclass
class _Baseline:
    model: str  # "geometric" or "angular"
    screen_point: Optional[np.ndarray]  # S in cm, camera frame; geometric model only
    gaze_bias: np.ndarray  # (yaw, pitch)
    head_bias: np.ndarray  # (yaw, pitch)
    eye_base: np.ndarray  # typical eye-in-head (yaw, pitch)
    roll: float
    iod_frac: float
    center: Tuple[float, float]
    distance_cm: float
    camera_offset: Tuple[float, float] = (0.0, 0.0)  # camera direction minus screen direction
    lid_base: Tuple[float, float] = (0.0, 0.0)  # on-screen eyeLookDown and eyeBlink
    ear_base: float = 0.0  # on-screen eye opening
    gaze_bias0: Optional[np.ndarray] = None  # biases at calibration; drift is limited around them
    head_bias0: Optional[np.ndarray] = None
    median_position: Optional[np.ndarray] = None


@dataclass
class CalibrationSummary:
    calibrated: bool = False
    model: Optional[str] = None
    camera_offset_yaw_deg: float = 0.0
    camera_offset_pitch_deg: float = 0.0
    calibration_distance_cm: float = 0.0
    events: List[CalibrationEvent] = field(default_factory=list)


class _Ema:
    def __init__(self):
        self.value = None

    def update(self, x, alpha: float):
        x = np.asarray(x, dtype=np.float64)
        self.value = x.copy() if self.value is None else self.value + alpha * (x - self.value)
        return self.value

    def reset(self):
        self.value = None


def intersect_camera_plane(position: np.ndarray, direction: np.ndarray) -> Optional[np.ndarray]:
    """Return where the ray position + l * direction crosses z = 0, or None if degenerate."""
    if position is None or position[2] > -5.0 or direction[2] < 0.2:
        return None
    lam = -position[2] / direction[2]
    point = position + lam * direction
    if np.linalg.norm(point[:2]) > 250.0:  # implausibly far from the camera
        return None
    return point


class AdaptiveCalibrator:
    """Learns the screen location for the current candidate and judges each frame against it."""

    def __init__(self, cfg: CalibrationConfig, thresh: ThresholdsConfig):
        self.cfg = cfg
        self.thresh = thresh
        self.events: List[CalibrationEvent] = []
        self._baseline: Optional[_Baseline] = None
        self._posture_base: Optional[Tuple[float, float]] = None  # (drop ratio, tilt)
        self._posture_samples: Deque[Tuple[float, float]] = deque(maxlen=90)
        self._samples: Deque[_Sample] = deque()
        self._calib_start: Optional[float] = None
        self._pending_reason: Optional[str] = "initial calibration"
        self._last_t: Optional[float] = None
        self._last_face_t: float = -1e9
        self._last_open_eye = np.zeros(2)
        self._closed_since: Optional[float] = None
        self._change_since: Optional[float] = None
        self._previous: Optional[_Baseline] = None  # restored if an automatic recalibration is rejected
        self._eyes_down_since: Optional[float] = None
        self._ema_head = _Ema()
        self._ema_eye = _Ema()
        self._ema_pos = _Ema()
        self._ema_roll = _Ema()

    @property
    def is_calibrated(self) -> bool:
        return self._baseline is not None

    def request_recalibration(self, reason: str = "manual request", timestamp: float = 0.0, automatic: bool = False):
        """Start a new calibration.

        An automatic recalibration keeps the current baseline and restores it if the new
        screen direction is implausibly far from the old one.
        """
        logger.info(f"Recalibration requested: {reason}")
        self._previous = (self._baseline or self._previous) if automatic else None
        self._baseline = None
        self._samples.clear()
        self._calib_start = None
        self._pending_reason = reason
        self._change_since = None
        self._posture_base = None
        self._posture_samples.clear()
        self.events.append(CalibrationEvent(timestamp, reason))

    def summary(self) -> CalibrationSummary:
        s = CalibrationSummary(events=list(self.events))
        if self._baseline is not None:
            b = self._baseline
            s.calibrated = True
            s.model = b.model
            s.camera_offset_yaw_deg, s.camera_offset_pitch_deg = b.camera_offset
            s.calibration_distance_cm = b.distance_cm
        return s

    def update(self, face: FaceGazeResult, pose: PoseResult, timestamp: float) -> CalibratedObservation:
        dt = 0.0 if self._last_t is None else max(0.0, min(0.5, timestamp - self._last_t))
        self._last_t = timestamp
        obs = CalibratedObservation(face_present=face.face_detected)

        if not face.face_detected:
            if timestamp - self._last_face_t > 0.5:
                for e in (self._ema_head, self._ema_eye, self._ema_pos, self._ema_roll):
                    e.reset()
            obs.status = CALIBRATED if self.is_calibrated else (CALIBRATING if self._samples else WAITING)
            obs.progress = 1.0 if self.is_calibrated else self._progress(timestamp)
            obs.message = "Face not visible - please face your screen" if pose.pose_detected else "No one in view"
            self._evaluate_posture(pose, obs, face_present=False)
            return obs
        self._last_face_t = timestamp

        sample = self._make_sample(face, timestamp)
        obs.eye_reliability = sample.eye_weight
        obs.threshold_scale = 1.0 + self.cfg.far_threshold_boost * (1.0 - sample.eye_weight)
        obs.distance_cm = float(face.distance_cm)

        if not self.is_calibrated:
            self._collect(sample, face, pose, timestamp)
            obs.status = CALIBRATED if self.is_calibrated else CALIBRATING
            obs.progress = 1.0 if self.is_calibrated else self._progress(timestamp)
            if not self.is_calibrated:
                obs.message = f"Calibrating - look at your screen normally ({obs.progress * 100:.0f}%)"
                self._evaluate_posture(pose, obs, face_present=True)
                return obs

        self._check_setup_change(sample, timestamp, obs)
        if not self.is_calibrated:  # the setup change triggered a recalibration
            obs.status = CALIBRATING
            obs.message = "Setup changed - recalibrating, look at your screen"
            self._evaluate_posture(pose, obs, face_present=True)
            return obs

        obs.status = CALIBRATED
        obs.progress = 1.0
        obs.model = self._baseline.model
        self._evaluate_gaze(sample, face, obs, dt)
        self._evaluate_posture(pose, obs, face_present=True)
        obs.message = self._guidance(face, sample)
        return obs

    def _make_sample(self, face: FaceGazeResult, timestamp: float) -> _Sample:
        w, h = face.frame_size if face.frame_size[0] else (1, 1)
        r = self._eye_reliability(face.iod_px)
        alpha = self.cfg.smoothing_alpha_far + r * (self.cfg.smoothing_alpha_near - self.cfg.smoothing_alpha_far)

        head = self._ema_head.update([face.head_pose.yaw, face.head_pose.pitch], alpha)
        roll = float(self._ema_roll.update([face.head_pose.roll], alpha)[0])
        eye_raw = np.array([face.gaze.eye_yaw, face.gaze.eye_pitch])
        if face.eyes_closed:
            if self._closed_since is None:
                self._closed_since = timestamp
            # A blink distorts eye gaze, so hold the last open-eye value for the length of a
            # blink. Longer closures are kept, as they usually mean the candidate is looking down.
            if timestamp - self._closed_since <= BLINK_HOLD_SECONDS:
                eye_raw = self._last_open_eye
        else:
            self._closed_since = None
            self._last_open_eye = eye_raw
        eye = self._ema_eye.update(eye_raw, alpha)
        pos = None
        if face.position_cm is not None:
            pos = self._ema_pos.update(face.position_cm, alpha)

        x1, y1, x2, y2 = face.face_bbox if face.face_bbox else (0, 0, 0, 0)
        return _Sample(
            t=timestamp,
            position=None if pos is None else pos.copy(),
            head_yaw=float(head[0]),
            head_pitch=float(head[1]),
            eye_yaw=float(eye[0]),
            eye_pitch=float(eye[1]),
            roll=roll,
            eye_weight=r,
            iod_frac=face.iod_px / float(w),
            center=((x1 + x2) / 2.0 / w, (y1 + y2) / 2.0 / h),
            look_down=float(face.look_down),
            blink=float(face.blink_score),
            ear=float(face.avg_ear),
        )

    def _eye_reliability(self, iod_px: float) -> float:
        near, far = self.cfg.eye_reliable_iod_near_px, self.cfg.eye_reliable_iod_far_px
        return float(np.clip((iod_px - far) / max(1e-6, near - far), 0.0, 1.0))

    @staticmethod
    def _eye_effective(s: _Sample, eye_base: np.ndarray) -> np.ndarray:
        """Return eye rotation, faded towards the calibrated value as reliability drops."""
        eye = np.array([s.eye_yaw, s.eye_pitch])
        return eye_base + s.eye_weight * (eye - eye_base)

    def _progress(self, timestamp: float) -> float:
        if not self._samples:
            return 0.0
        span = self._samples[-1].t - self._samples[0].t
        return float(min(0.99, span / self.cfg.calibration_seconds, len(self._samples) / self.cfg.min_samples))

    def _collect(self, s: _Sample, face: FaceGazeResult, pose: PoseResult, timestamp: float):
        if self._calib_start is None:
            self._calib_start = timestamp
        if pose.shoulders_visible:
            self._posture_samples.append((pose.head_drop_ratio, pose.shoulder_tilt_deg))
        if face.eyes_closed or face.num_faces > 1:
            return
        self._samples.append(s)
        while self._samples and s.t - self._samples[0].t > self.cfg.calibration_seconds:
            self._samples.popleft()

        span = self._samples[-1].t - self._samples[0].t if self._samples else 0.0
        enough = span >= self.cfg.calibration_seconds * 0.95 and len(self._samples) >= self.cfg.min_samples
        timed_out = timestamp - self._calib_start >= self.cfg.max_calibration_seconds and len(self._samples) >= max(
            5, self.cfg.min_samples // 3
        )
        if not (enough or timed_out):
            return
        baseline, spread = self._fit(list(self._samples))
        if spread > self.cfg.max_stable_spread_deg and not timed_out:
            return  # gaze not yet steady
        if self._previous is not None and not self._plausible_recalibration(baseline):
            # Steady, but not at the screen (for example reading a phone): keep the old baseline.
            logger.warning(
                "Automatic recalibration rejected: the candidate was looking away from the "
                "screen. Keeping the previous calibration."
            )
            self.events.append(CalibrationEvent(timestamp, "auto recalibration rejected (gaze off-screen)"))
            self._baseline, self._previous = self._previous, None
            self._samples.clear()
            self._calib_start = None
            self._pending_reason = None
            return
        self._previous = None
        self._finish(baseline, timestamp)

    def _plausible_recalibration(self, new: _Baseline) -> bool:
        """Check that the new screen direction is close to the old one from the same head position."""
        old = self._previous
        pos = new.median_position
        old_dir = np.array(self._expected(pos, old.screen_point)) + old.gaze_bias
        new_dir = np.array(self._expected(pos, new.screen_point)) + new.gaze_bias
        diff = np.array([wrap_angle_deg(v) for v in new_dir - old_dir])
        return float(np.hypot(*diff)) <= self.cfg.auto_recalibration_max_change_deg

    def _fit(self, samples: List[_Sample]) -> Tuple[_Baseline, float]:
        eyes = np.array([[s.eye_yaw, s.eye_pitch] for s in samples])
        weights = np.array([s.eye_weight for s in samples])
        eye_base = np.median(eyes[weights > 0.3], axis=0) if np.any(weights > 0.3) else np.zeros(2)

        heads = np.array([[s.head_yaw, s.head_pitch] for s in samples])
        gazes = np.array([[s.head_yaw, s.head_pitch] + self._eye_effective(s, eye_base) for s in samples])
        spread = float(np.max(np.median(np.abs(gazes - np.median(gazes, axis=0)), axis=0)))

        # Locate the screen by intersecting the gaze rays with the camera plane.
        hits = []
        for s, g in zip(samples, gazes):
            p = intersect_camera_plane(s.position, angles_to_direction(*g))
            if p is not None:
                hits.append(p)
        model, screen = "angular", None
        if len(hits) >= 0.6 * len(samples):
            screen = np.median(np.array(hits), axis=0)
            screen[2] = 0.0
            model = "geometric"

        expected = np.array([self._expected(s.position, screen) for s in samples])
        gaze_bias = np.median(gazes - expected, axis=0)
        head_bias = np.median(heads - expected, axis=0)

        positions = [s.position for s in samples if s.position is not None]
        med_pos = np.median(np.array(positions), axis=0) if positions else None
        cam_offset = (0.0, 0.0)
        if med_pos is not None:
            cam = direction_to_angles(-med_pos)
            scr = np.array(self._expected(med_pos, screen)) + gaze_bias
            cam_offset = (wrap_angle_deg(cam[0] - scr[0]), wrap_angle_deg(cam[1] - scr[1]))

        baseline = _Baseline(
            model=model,
            screen_point=screen,
            gaze_bias=gaze_bias,
            head_bias=head_bias,
            eye_base=eye_base,
            roll=float(np.median([s.roll for s in samples])),
            iod_frac=float(np.median([s.iod_frac for s in samples])),
            center=(float(np.median([s.center[0] for s in samples])), float(np.median([s.center[1] for s in samples]))),
            distance_cm=float(np.linalg.norm(med_pos)) if med_pos is not None else 0.0,
            camera_offset=cam_offset,
            lid_base=(float(np.median([s.look_down for s in samples])), float(np.median([s.blink for s in samples]))),
            ear_base=float(np.median([s.ear for s in samples])),
            gaze_bias0=gaze_bias.copy(),
            head_bias0=head_bias.copy(),
            median_position=med_pos,
        )
        return baseline, spread

    def _finish(self, baseline: _Baseline, timestamp: float):
        self._baseline = baseline
        if self._posture_samples:
            arr = np.array(self._posture_samples)
            self._posture_base = (float(np.median(arr[:, 0])), float(np.median(arr[:, 1])))
        self._samples.clear()
        self._calib_start = None
        logger.info(
            f"Calibrated ({baseline.model} model, {self._pending_reason}): camera is "
            f"{baseline.camera_offset[0]:+.0f} deg horizontally / {baseline.camera_offset[1]:+.0f} deg "
            f"vertically from the screen direction, distance ~{baseline.distance_cm:.0f} cm"
        )
        if not self.events:
            self.events.append(CalibrationEvent(timestamp, self._pending_reason or "calibration"))
        self._pending_reason = None

    @staticmethod
    def _expected(position: Optional[np.ndarray], screen: Optional[np.ndarray]) -> Tuple[float, float]:
        """Return the direction (yaw, pitch) from the head to the screen point."""
        if screen is None or position is None:
            return (0.0, 0.0)
        return direction_to_angles(screen - position)

    def _evaluate_gaze(self, s: _Sample, face: FaceGazeResult, obs: CalibratedObservation, dt: float):
        b = self._baseline
        expected = np.array(self._expected(s.position, b.screen_point))
        head = np.array([s.head_yaw, s.head_pitch])
        gaze = head + self._eye_effective(s, b.eye_base)

        gaze_dev = gaze - expected - b.gaze_bias
        head_dev = head - expected - b.head_bias
        gaze_dev = np.array([wrap_angle_deg(v) for v in gaze_dev])
        head_dev = np.array([wrap_angle_deg(v) for v in head_dev])
        roll_dev = wrap_angle_deg(s.roll - b.roll)

        k = obs.threshold_scale
        T = self.thresh
        looking = (
            abs(gaze_dev[0]) <= T.gaze_yaw_threshold_deg * k
            and -T.gaze_pitch_down_deg * k <= gaze_dev[1] <= T.gaze_pitch_up_deg * k
        )
        facing = (
            abs(head_dev[0]) <= T.head_yaw_threshold_deg * k
            and -T.head_pitch_down_deg * k <= head_dev[1] <= T.head_pitch_up_deg * k
            and abs(roll_dev) <= T.head_roll_threshold_deg * k
        )

        # Eyes lowered with the head level, as when reading a phone or notes in the lap.
        eyes_down = self._eyes_down(s, face, obs)
        if eyes_down and looking:
            looking = False
            gaze_dev[1] = min(gaze_dev[1], -T.gaze_pitch_down_deg * k - 1.0)

        direction = "CENTER"
        if abs(gaze_dev[0]) > T.gaze_yaw_threshold_deg * k:
            direction = "RIGHT" if gaze_dev[0] > 0 else "LEFT"
        elif gaze_dev[1] < -T.gaze_pitch_down_deg * k:
            direction = "DOWN"
        elif gaze_dev[1] > T.gaze_pitch_up_deg * k:
            direction = "UP"

        obs.gaze_yaw_dev, obs.gaze_pitch_dev = float(gaze_dev[0]), float(gaze_dev[1])
        obs.head_yaw_dev, obs.head_pitch_dev = float(head_dev[0]), float(head_dev[1])
        obs.head_roll_dev = float(roll_dev)
        obs.is_looking_at_screen = looking
        obs.is_facing_screen = facing
        obs.gaze_direction = direction
        face.head_pose.is_facing_screen = facing
        face.gaze.is_looking_at_screen = looking
        face.gaze.gaze_direction = direction

        # Drift tracking, only from clearly on-screen, open-eye, single-face frames.
        core = self.cfg.adaptation_core_fraction
        in_core = (
            abs(gaze_dev[0]) <= T.gaze_yaw_threshold_deg * core
            and abs(gaze_dev[1]) <= min(T.gaze_pitch_up_deg, T.gaze_pitch_down_deg) * core
        )
        if in_core and not eyes_down and not face.eyes_closed and face.num_faces <= 1 and dt > 0:
            a = dt / self.cfg.adaptation_time_constant_s
            cap = self.cfg.max_adaptation_drift_deg
            b.gaze_bias = b.gaze_bias + a * gaze_dev
            b.head_bias = b.head_bias + a * head_dev
            if b.gaze_bias0 is not None:
                b.gaze_bias = np.clip(b.gaze_bias, b.gaze_bias0 - cap, b.gaze_bias0 + cap)
                b.head_bias = np.clip(b.head_bias, b.head_bias0 - cap, b.head_bias0 + cap)
            b.roll += a * roll_dev
            lb = b.lid_base
            b.lid_base = (lb[0] + a * (s.look_down - lb[0]), lb[1] + a * (s.blink - lb[1]))
            b.ear_base += a * (s.ear - b.ear_base)

    def _eyes_down(self, s: _Sample, face: FaceGazeResult, obs: CalibratedObservation) -> bool:
        """Detect lowered eyes relative to the candidate's on-screen baseline.

        Requires the eyes to be large enough in the image to measure reliably.
        """
        cfg = self.cfg
        if s.eye_weight < 0.5:
            self._eyes_down_since = None
            return False
        base_down, base_lid = self._baseline.lid_base
        look_rise, lid_rise = s.look_down - base_down, s.blink - base_lid
        open_ratio = s.ear / self._baseline.ear_base if self._baseline.ear_base > 1e-3 else 1.0
        obs.eye_metrics = (look_rise, lid_rise, open_ratio)
        closed_long = (
            face.eyes_closed
            and self._closed_since is not None
            and s.t - self._closed_since >= cfg.eyes_down_closed_seconds
        )
        lids_lowered = lid_rise >= cfg.eyes_down_combined_lid_rise or open_ratio <= cfg.eyes_down_open_ratio
        now = (
            look_rise >= cfg.eyes_down_look_rise
            or (look_rise >= cfg.eyes_down_combined_look_rise and lids_lowered)
            or closed_long
        )
        if not now:
            self._eyes_down_since = None
            return False
        if self._eyes_down_since is None:
            self._eyes_down_since = s.t
        obs.eyes_down = s.t - self._eyes_down_since >= cfg.eyes_down_min_seconds or closed_long
        return obs.eyes_down

    def _evaluate_posture(self, pose: PoseResult, obs: CalibratedObservation, face_present: bool):
        status, upright, slouch = "UNKNOWN", True, False
        if not pose.pose_detected or (not pose.in_frame and not face_present):
            status, upright = ("OUT_OF_FRAME", False) if not face_present else ("UNKNOWN", True)
        elif pose.shoulders_visible:
            if self._posture_base is None and self.is_calibrated:
                # Shoulders were out of view during calibration; learn the baseline now.
                self._posture_samples.append((pose.head_drop_ratio, pose.shoulder_tilt_deg))
                if len(self._posture_samples) >= 30:
                    arr = np.array(self._posture_samples)
                    self._posture_base = (float(np.median(arr[:, 0])), float(np.median(arr[:, 1])))
            if self._posture_base is not None:
                base_drop, base_tilt = self._posture_base
                slouch = pose.head_drop_ratio < base_drop * (1.0 - self.thresh.posture_slouch_drop_ratio)
                lean = abs(pose.shoulder_tilt_deg - base_tilt) > self.thresh.shoulder_tilt_threshold_deg
                if slouch:
                    status, upright = "SLOUCHING", False
                elif lean:
                    status, upright = "LEANING", False
                else:
                    status = "NORMAL"
        # With the shoulders out of view, posture stays UNKNOWN and is not penalised.
        obs.posture_status, obs.is_upright, obs.is_slouching = status, upright, slouch
        pose.posture_status, pose.is_upright, pose.is_slouching = status, upright, slouch

    def _check_setup_change(self, s: _Sample, timestamp: float, obs: CalibratedObservation):
        """Recalibrate after a large move. Only needed for the angular model."""
        b = self._baseline
        if b.model == "geometric" or b.iod_frac <= 0:
            self._change_since = None
            return
        ratio = s.iod_frac / b.iod_frac
        shift = math.hypot(s.center[0] - b.center[0], s.center[1] - b.center[1])
        changed = (
            ratio > self.cfg.recalibrate_on_distance_ratio
            or ratio < 1.0 / self.cfg.recalibrate_on_distance_ratio
            or shift > self.cfg.recalibrate_on_shift_fraction
        )
        if not changed:
            self._change_since = None
            return
        if self._change_since is None:
            self._change_since = timestamp
        elif timestamp - self._change_since >= self.cfg.setup_change_hold_seconds:
            reason = (
                f"distance changed ({'closer' if ratio > 1 else 'farther'})"
                if abs(math.log(max(ratio, 1e-6))) > math.log(self.cfg.recalibrate_on_distance_ratio)
                else "seating position changed"
            )
            obs.recalibration_reason = reason
            self.request_recalibration(f"auto: {reason}", timestamp, automatic=True)

    def _guidance(self, face: FaceGazeResult, s: _Sample) -> str:
        w, h = face.frame_size
        if face.face_bbox is not None and w:
            x1, y1, x2, y2 = face.face_bbox
            if s.iod_frac > 0.42:
                return "Very close to the camera - please sit back a little"
            if x1 < 2 or y1 < 2 or x2 > w - 2 or y2 > h - 2:
                return "Face partly outside the camera view"
        if s.eye_weight <= 0.0:
            return "Far from camera - using head direction only"
        return ""
