"""Face landmarks, 3D head pose and eye gaze from MediaPipe's FaceLandmarker.

* Distance: MediaPipe's face detector is short-range and misses faces beyond about 1.5 m.
  Measurements are therefore made on a crop around the head, located from the face track,
  the body pose or the person box, and upscaled so that small faces keep full landmark
  resolution.
* Position in the frame: the model reports head rotation as it appears in the image it is
  given, and its full-frame transformation only partly corrects for a face away from the
  image centre (about 25 degrees off at the edge). Measuring on a crop centred on the head
  and rotating the result by the crop's viewing direction gives the head direction in
  camera space.

The full-frame pass is used to find and count faces. Results are raw measurements in
camera space; AdaptiveCalibrator decides whether the candidate is looking at the screen.
"""

import logging
import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks.python import vision

    MEDIAPIPE_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only without mediapipe
    MEDIAPIPE_AVAILABLE = False

from config import CameraConfig, FaceMeshConfig, ThresholdsConfig
from .runtime import (
    camera_rotation_towards,
    create_landmarker,
    direction_to_angles,
    ensure_model,
    focal_length_px,
    pixel_ray,
)

logger = logging.getLogger(__name__)

# Face mesh landmark indices. Eye "a" is on the image left (the subject's right eye) and
# eye "b" on the image right.
LANDMARK_INDICES = {
    "nose_tip": 1,
    "nose_bridge": 168,
    "chin": 152,
    "eye_a_outer": 33,
    "eye_a_inner": 133,
    "eye_a_top": 159,
    "eye_a_bottom": 145,
    "iris_a": 468,
    "eye_b_inner": 362,
    "eye_b_outer": 263,
    "eye_b_top": 386,
    "eye_b_bottom": 374,
    "iris_b": 473,
}

# The visible eye is about 2.3 eyeball radii wide, so an iris offset of r eye widths
# corresponds to an eye rotation of about asin(2.3 r).
EYE_WIDTH_TO_RADIUS = 2.3
# Approximate degrees of vertical eye rotation per unit of eyeLookUp/eyeLookDown score.
EYE_BLENDSHAPE_TO_DEG = 25.0

Box = Tuple[float, float, float, float]  # x1, y1, x2, y2
Region = Tuple[float, float, float]  # centre x, centre y, side (pixels)


@dataclass
class HeadPose:
    # Orientation in the camera frame, in degrees. Positive yaw is towards image-right,
    # positive pitch is up and positive roll is a clockwise tilt in the image.
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    # Set by the calibrator.
    is_facing_screen: bool = True


@dataclass
class GazeEstimate:
    # Eye rotation relative to the head, in degrees, with HeadPose's sign conventions.
    eye_yaw: float = 0.0
    eye_pitch: float = 0.0
    # Set by the calibrator. One of "CENTER", "LEFT", "RIGHT", "UP", "DOWN" (image frame).
    gaze_direction: str = "CENTER"
    is_looking_at_screen: bool = True


@dataclass
class FaceGazeResult:
    face_detected: bool = False
    num_faces: int = 0
    head_pose: HeadPose = field(default_factory=HeadPose)
    gaze: GazeEstimate = field(default_factory=GazeEstimate)
    left_ear: float = 0.3
    right_ear: float = 0.3
    avg_ear: float = 0.3
    blink_score: float = 0.0
    eyes_closed: bool = False
    mouth_open: float = 0.0  # jawOpen blendshape
    look_down: float = 0.0  # mean eyeLookDown blendshape
    landmarks_2d: Optional[np.ndarray] = None  # (478, 2) full-frame pixel coordinates
    face_bbox: Optional[Box] = None
    position_cm: Optional[np.ndarray] = None  # head position in the camera frame
    distance_cm: float = 0.0
    iod_px: float = 0.0  # distance between outer eye corners
    detection_mode: str = "none"  # "near", "far", "full", "zoom", "mock" or "none"
    frame_size: Tuple[int, int] = (0, 0)  # (width, height)


class FaceGazeEstimator:
    """Measures head pose, eye gaze and eye openness for the main face in each frame."""

    def __init__(
        self,
        face_cfg: FaceMeshConfig,
        thresh_cfg: ThresholdsConfig,
        camera_cfg: Optional[CameraConfig] = None,
        mock: bool = False,
        auto_download: bool = True,
        use_gpu: bool = False,
    ):
        self.cfg = face_cfg
        self.thresh = thresh_cfg
        self.camera = camera_cfg or CameraConfig()
        self.mock = mock
        self._video = None
        self._image = None
        self._last_ts_ms = -1
        self._track_region: Optional[Region] = None
        self._track_time: float = -1e9
        self._frame_counter = 0
        self._face_count = 0

        if mock:
            logger.warning("Face estimator running in mock mode")
            return
        if not MEDIAPIPE_AVAILABLE:
            raise RuntimeError("mediapipe is not installed. Run: pip install -r requirements.txt")

        model_path = ensure_model(self.cfg.model_path, self.cfg.model_url, auto_download)

        def make(mode, num_faces):
            return create_landmarker(
                vision.FaceLandmarker,
                vision.FaceLandmarkerOptions,
                model_path,
                use_gpu,
                "FaceLandmarker",
                running_mode=mode,
                num_faces=num_faces,
                min_face_detection_confidence=self.cfg.min_detection_confidence,
                min_face_presence_confidence=self.cfg.min_presence_confidence,
                min_tracking_confidence=self.cfg.min_tracking_confidence,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )

        # A video-mode landmarker for the full frame and an image-mode one for head crops.
        self._video, d1 = make(vision.RunningMode.VIDEO, self.cfg.max_num_faces)
        self._image, d2 = make(vision.RunningMode.IMAGE, 1)
        self.delegate = d1 if d1 == d2 else f"{d1}/{d2}"
        logger.info(f"Face landmarker running on {self.delegate}")

    def close(self):
        for lm in (self._video, self._image):
            if lm is not None:
                lm.close()
        self._video = self._image = None

    def reset_tracking(self):
        self._track_region = None

    def estimate(
        self,
        frame_bgr: np.ndarray,
        timestamp: float = 0.0,
        head_hint: Optional[Region] = None,
        person_box: Optional[Box] = None,
    ) -> FaceGazeResult:
        """Measure the main face in a frame.

        Args:
            frame_bgr: full camera frame.
            timestamp: seconds, increasing within a session.
            head_hint: (cx, cy, side) head region from the pose estimator, if known.
            person_box: the candidate's person box, if known, used to find distant faces.
        """
        h, w = frame_bgr.shape[:2]
        if self.mock:
            return self._mock_result(frame_bgr)

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self._frame_counter += 1
        track_valid = self._track_region is not None and timestamp - self._track_time <= self.cfg.roi_track_timeout_s

        # Search the full frame when there is no track, and periodically while tracking to
        # count faces and re-acquire.
        full_res: Optional[FaceGazeResult] = None
        if not track_valid or self._frame_counter % self.cfg.full_frame_every_n == 0:
            full_res, self._face_count = self._detect_full(rgb, timestamp)

        # Measure on a head crop, which makes angles independent of the face's position in
        # the frame and keeps distant faces large enough to analyse.
        regions = []
        if full_res is not None:
            regions.append(self._region_from_box(full_res.face_bbox))
        if track_valid:
            regions.append(self._track_region)
        if head_hint is not None:
            regions.append(head_hint)
        if person_box is not None:
            regions.append(self._region_from_person(person_box))

        for region in regions:
            res = self._detect_zoom(rgb, region)
            if res is not None:
                res.num_faces = max(1, self._face_count)
                return self._remember(res, timestamp)

        if full_res is not None:  # no crop succeeded; use the full-frame measurement
            return self._remember(full_res, timestamp)

        if track_valid and self._frame_counter % self.cfg.full_frame_every_n != 0:
            # The track was lost; search the full frame once before giving up.
            full_res, self._face_count = self._detect_full(rgb, timestamp)
            if full_res is not None:
                res = self._detect_zoom(rgb, self._region_from_box(full_res.face_bbox)) or full_res
                res.num_faces = max(1, self._face_count)
                return self._remember(res, timestamp)

        self.reset_tracking()
        self._face_count = 0
        return FaceGazeResult(frame_size=(w, h))

    def _detect_full(self, rgb: np.ndarray, timestamp: float):
        h, w = rgb.shape[:2]
        ts_ms = int(round(timestamp * 1000.0))
        if ts_ms <= self._last_ts_ms:  # video mode requires strictly increasing timestamps
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        out = self._video.detect_for_video(mp_img, ts_ms)
        if not out.face_landmarks:
            return None, 0

        # The main face is the largest, i.e. the closest to the camera.
        spans = []
        for lms in out.face_landmarks:
            a, b = lms[LANDMARK_INDICES["eye_a_outer"]], lms[LANDMARK_INDICES["eye_b_outer"]]
            spans.append(math.hypot((a.x - b.x) * w, (a.y - b.y) * h))
        idx = int(np.argmax(spans))
        res = self._build_result(out, idx, crop_origin=(0.0, 0.0), crop_size=(w, h), full_size=(w, h))
        res.num_faces = len(out.face_landmarks)
        res.detection_mode = "full"
        return res, len(out.face_landmarks)

    def _detect_zoom(self, rgb: np.ndarray, region: Region) -> Optional[FaceGazeResult]:
        h, w = rgb.shape[:2]
        cx, cy, side = region
        side = max(side, 32.0)
        x1, y1 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        x2, y2 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
        if x2 - x1 < 16 or y2 - y1 < 16:
            return None
        crop = rgb[y1:y2, x1:x2]
        scale = max(1.0, self.cfg.roi_target_size_px / float(max(crop.shape[:2])))  # never downscale
        if scale > 1.0:
            size = (int(round((x2 - x1) * scale)), int(round((y2 - y1) * scale)))
            crop = cv2.resize(crop, size, interpolation=cv2.INTER_CUBIC)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop))
        out = self._image.detect(mp_img)
        if not out.face_landmarks:
            return None
        res = self._build_result(
            out, 0, crop_origin=(float(x1), float(y1)), crop_size=(x2 - x1, y2 - y1), full_size=(w, h)
        )
        res.detection_mode = "zoom"
        return res

    def _build_result(
        self, out, idx: int, crop_origin: Tuple[float, float], crop_size: Tuple[int, int], full_size: Tuple[int, int]
    ) -> FaceGazeResult:
        """Convert one FaceLandmarker detection to full-frame coordinates.

        `crop_origin` and `crop_size` give the analysed region of the full frame. Landmarks
        are normalised, so upscaling the crop does not affect the mapping.
        """
        full_w, full_h = full_size
        crop_w, crop_h = crop_size
        lms = out.face_landmarks[idx]

        # Normalised coordinates to crop pixels to full-frame pixels
        pts = np.array([[lm.x * crop_w, lm.y * crop_h] for lm in lms], dtype=np.float64)
        pts = pts + np.array(crop_origin)

        res = FaceGazeResult(face_detected=True, num_faces=1, frame_size=(full_w, full_h))
        res.landmarks_2d = pts
        x_min, y_min = pts.min(axis=0)
        x_max, y_max = pts.max(axis=0)
        res.face_bbox = (float(x_min), float(y_min), float(x_max), float(y_max))
        L = LANDMARK_INDICES
        res.iod_px = float(np.linalg.norm(pts[L["eye_b_outer"]] - pts[L["eye_a_outer"]]))

        # Head position and direction in the camera frame
        if out.facial_transformation_matrixes:
            M = np.asarray(out.facial_transformation_matrixes[idx], dtype=np.float64)
            R, t = M[:3, :3], M[:3, 3].copy()
            forward = R @ np.array([0.0, 0.0, 1.0])
            if crop_size != full_size:
                # The crop acts as a narrower camera aimed at its centre. Depth scales with
                # the focal-length ratio; lateral offsets are unchanged.
                t[2] *= full_h / float(crop_h)
                f_full = focal_length_px(full_h, self.camera.vertical_fov_deg)
                crop_cx = crop_origin[0] + crop_w / 2.0
                crop_cy = crop_origin[1] + crop_h / 2.0
                R_c = camera_rotation_towards(pixel_ray(crop_cx, crop_cy, full_w, full_h, f_full))
                t = R_c @ t
                forward = R_c @ forward
            res.position_cm = t
            res.distance_cm = float(np.linalg.norm(t))
            yaw, pitch = direction_to_angles(forward)
        else:  # pragma: no cover - the matrices are always present when requested
            yaw, pitch = self._fallback_head_angles(pts)
        eye_vec = pts[L["eye_b_outer"]] - pts[L["eye_a_outer"]]
        roll = math.degrees(math.atan2(eye_vec[1], eye_vec[0]))
        res.head_pose = HeadPose(yaw=yaw, pitch=pitch, roll=roll)

        # Blendshapes
        bs: Dict[str, float] = {}
        if out.face_blendshapes and idx < len(out.face_blendshapes):
            bs = {c.category_name: float(c.score) for c in out.face_blendshapes[idx]}

        res.mouth_open = bs.get("jawOpen", 0.0)
        res.look_down = (bs.get("eyeLookDownLeft", 0.0) + bs.get("eyeLookDownRight", 0.0)) / 2.0

        # Eye openness
        res.left_ear = self._ear(pts, L["eye_a_top"], L["eye_a_bottom"], L["eye_a_outer"], L["eye_a_inner"])
        res.right_ear = self._ear(pts, L["eye_b_top"], L["eye_b_bottom"], L["eye_b_inner"], L["eye_b_outer"])
        res.avg_ear = (res.left_ear + res.right_ear) / 2.0
        if "eyeBlinkLeft" in bs:
            res.blink_score = (bs["eyeBlinkLeft"] + bs.get("eyeBlinkRight", 0.0)) / 2.0
            res.eyes_closed = res.blink_score > self.thresh.eye_closed_blink_score
        else:
            res.eyes_closed = res.avg_ear < self.thresh.eye_closed_ear_threshold

        # Eye gaze relative to the head
        res.gaze = self._estimate_eye_gaze(pts, bs)
        return res

    def _estimate_eye_gaze(self, pts: np.ndarray, bs: Dict[str, float]) -> GazeEstimate:
        """Estimate eye rotation relative to the head.

        Horizontal: the iris offset from the eye centre along the eye axis, so head roll
        does not affect it, averaged over both eyes weighted by their visible width.
        Vertical: the eyeLookUp/eyeLookDown blendshapes, which are much steadier than the
        iris's small vertical movement; the iris offset is the fallback.
        """
        L = LANDMARK_INDICES
        h_vals, v_vals, weights = [], [], []
        for left_i, right_i, iris_i in (
            (L["eye_a_outer"], L["eye_a_inner"], L["iris_a"]),
            (L["eye_b_inner"], L["eye_b_outer"], L["iris_b"]),
        ):
            if iris_i >= len(pts):
                continue
            e = pts[right_i] - pts[left_i]
            width = float(np.linalg.norm(e))
            if width < 1e-3:
                continue
            ex = e / width
            ey = np.array([-ex[1], ex[0]])  # perpendicular, pointing down in the image
            rel = pts[iris_i] - (pts[left_i] + pts[right_i]) / 2.0
            h_vals.append(float(rel @ ex) / width)
            v_vals.append(float(rel @ ey) / width)
            weights.append(width)

        if not weights:
            return GazeEstimate()
        h_ratio = float(np.average(h_vals, weights=weights))
        v_ratio = float(np.average(v_vals, weights=weights))
        eye_yaw = math.degrees(math.asin(float(np.clip(h_ratio * EYE_WIDTH_TO_RADIUS, -1, 1))))

        if "eyeLookUpLeft" in bs:
            up = (bs["eyeLookUpLeft"] + bs.get("eyeLookUpRight", 0.0)) / 2.0
            down = (bs.get("eyeLookDownLeft", 0.0) + bs.get("eyeLookDownRight", 0.0)) / 2.0
            eye_pitch = (up - down) * EYE_BLENDSHAPE_TO_DEG
        else:
            eye_pitch = -math.degrees(math.asin(float(np.clip(v_ratio * EYE_WIDTH_TO_RADIUS, -1, 1))))

        return GazeEstimate(eye_yaw=eye_yaw, eye_pitch=eye_pitch)

    @staticmethod
    def _ear(pts, top, bottom, left, right) -> float:
        horizontal = np.linalg.norm(pts[left] - pts[right])
        if horizontal < 1e-6:
            return 0.3
        # Eye aspect ratio: lid opening over eye width, about 0.25-0.35 open and below 0.18 closed.
        return float(np.linalg.norm(pts[top] - pts[bottom]) / horizontal)

    @staticmethod
    def _fallback_head_angles(pts: np.ndarray) -> Tuple[float, float]:  # pragma: no cover
        L = LANDMARK_INDICES
        mid = (pts[L["eye_a_outer"]] + pts[L["eye_b_outer"]]) / 2.0
        span = np.linalg.norm(pts[L["eye_b_outer"]] - pts[L["eye_a_outer"]]) + 1e-6
        nose = pts[L["nose_tip"]]
        return float(np.degrees(np.arcsin(np.clip((nose[0] - mid[0]) / span * 2, -1, 1)))), 0.0

    def _remember(self, res: FaceGazeResult, timestamp: float) -> FaceGazeResult:
        res.detection_mode = "far" if res.iod_px < self.cfg.roi_trigger_iod_px else "near"
        self._track_region = self._region_from_box(res.face_bbox)
        self._track_time = timestamp
        return res

    def _region_from_box(self, box: Box) -> Region:
        x1, y1, x2, y2 = box
        side = max(x2 - x1, y2 - y1) * self.cfg.roi_padding
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0, side)

    @staticmethod
    def _region_from_person(box: Box) -> Region:
        """Estimate the head region as the top centre of a person box."""
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        side = min(bw, bh * 0.6)
        return ((x1 + x2) / 2.0, y1 + side * 0.5, side * 1.15)

    def _mock_result(self, frame_bgr: np.ndarray) -> FaceGazeResult:
        h, w = frame_bgr.shape[:2]
        res = FaceGazeResult(frame_size=(w, h))
        if frame_bgr.size > 0 and float(np.mean(frame_bgr)) > 5.0:
            res.face_detected = True
            res.num_faces = 1
            res.head_pose = HeadPose(yaw=0.0, pitch=0.0, roll=0.0)
            res.gaze = GazeEstimate()
            res.avg_ear = 0.28
            res.iod_px = 0.12 * w
            res.position_cm = np.array([0.0, 0.0, -60.0])
            res.distance_cm = 60.0
            res.face_bbox = (w * 0.4, h * 0.3, w * 0.6, h * 0.6)
            res.detection_mode = "mock"
        return res
