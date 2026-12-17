"""Upper-body pose from MediaPipe's PoseLandmarker.

Posture features are normalised by shoulder width, so moving closer to or further from the
camera does not look like slouching; AdaptiveCalibrator compares them with the candidate's
baseline. The estimator also locates the head, which the face estimator uses to find
distant faces, and the hands.
"""

import logging
import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks.python import vision

    MEDIAPIPE_AVAILABLE = True
except ImportError:  # pragma: no cover
    MEDIAPIPE_AVAILABLE = False

from config import BehaviorSignalsConfig, PoseConfig, ThresholdsConfig
from .runtime import create_landmarker, ensure_model

logger = logging.getLogger(__name__)

# MediaPipe Pose landmark indices
POSE_LANDMARKS = {
    "nose": 0,
    "left_eye": 2,
    "right_eye": 5,
    "left_ear": 7,
    "right_ear": 8,
    "mouth_left": 9,
    "mouth_right": 10,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_index": 19,
    "right_index": 20,
}
HEAD_POINTS = ("nose", "left_eye", "right_eye", "left_ear", "right_ear")
HAND_POINTS = ("left_wrist", "right_wrist", "left_index", "right_index")


@dataclass
class PoseResult:
    pose_detected: bool = False
    shoulders_visible: bool = False  # false when sitting close to the camera
    shoulder_width_px: float = 0.0
    shoulder_tilt_deg: float = 0.0  # signed slope of the shoulder line in the image
    head_to_shoulder_dist: float = 0.0  # vertical pixels from the nose to the shoulder centre
    head_drop_ratio: float = 0.0  # head_to_shoulder_dist / shoulder width
    in_frame: bool = True  # head comfortably inside the image
    head_region: Optional[Tuple[float, float, float]] = None  # (cx, cy, side) in pixels
    hand_points: List[Tuple[float, float]] = field(default_factory=list)  # visible wrists and fingers
    hand_at_ear: bool = False
    hand_at_mouth: bool = False
    # Set by the calibrator, relative to the candidate's baseline.
    is_slouching: bool = False
    is_upright: bool = True
    posture_status: str = "UNKNOWN"  # "NORMAL", "SLOUCHING", "LEANING", "OUT_OF_FRAME" or "UNKNOWN"
    landmarks_2d: Optional[np.ndarray] = None
    visibility: Optional[np.ndarray] = None


class PoseEstimator:
    """Extracts posture, head region and hand cues from each frame."""

    def __init__(
        self,
        pose_cfg: PoseConfig,
        thresh_cfg: ThresholdsConfig,
        mock: bool = False,
        auto_download: bool = True,
        use_gpu: bool = False,
        signals_cfg: Optional[BehaviorSignalsConfig] = None,
    ):
        self.cfg = pose_cfg
        self.thresh = thresh_cfg
        self.signals = signals_cfg or BehaviorSignalsConfig()
        self.mock = mock
        self._landmarker = None
        self._last_ts_ms = -1

        if mock:
            logger.warning("Pose estimator running in mock mode")
            return
        if not MEDIAPIPE_AVAILABLE:
            raise RuntimeError("mediapipe is not installed. Run: pip install -r requirements.txt")

        model_path = ensure_model(self.cfg.model_path, self.cfg.model_url, auto_download)
        self._landmarker, self.delegate = create_landmarker(
            vision.PoseLandmarker,
            vision.PoseLandmarkerOptions,
            model_path,
            use_gpu,
            "PoseLandmarker",
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=self.cfg.min_detection_confidence,
            min_pose_presence_confidence=self.cfg.min_presence_confidence,
            min_tracking_confidence=self.cfg.min_tracking_confidence,
        )
        logger.info(f"Pose landmarker running on {self.delegate}")

    def close(self):
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def estimate(self, frame_bgr: np.ndarray, timestamp: float = 0.0) -> PoseResult:
        if self.mock:
            return self._mock_result(frame_bgr)

        h, w = frame_bgr.shape[:2]
        ts_ms = int(round(timestamp * 1000.0))
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        out = self._landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), ts_ms
        )
        if not out.pose_landmarks:
            return PoseResult(pose_detected=False, in_frame=False, is_upright=False, posture_status="OUT_OF_FRAME")
        lms = out.pose_landmarks[0]
        pts = np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=np.float64)
        vis = np.array([lm.visibility if lm.visibility is not None else 1.0 for lm in lms])
        return self.analyse_landmarks(pts, vis, w, h)

    def analyse_landmarks(self, pts: np.ndarray, vis: np.ndarray, w: int, h: int) -> PoseResult:
        """Compute posture, head and hand features from pixel landmarks and their visibility."""
        P = POSE_LANDMARKS
        min_vis = self.cfg.min_landmark_visibility
        res = PoseResult(pose_detected=True, landmarks_2d=pts, visibility=vis)

        def visible(name: str, margin: float = 0.0) -> bool:
            x, y = pts[P[name]]
            return (
                vis[P[name]] >= min_vis
                and -margin * w <= x <= w * (1 + margin)
                and -margin * h <= y <= h * (1 + margin)
            )

        ls, rs, nose = pts[P["left_shoulder"]], pts[P["right_shoulder"]], pts[P["nose"]]

        # Head region
        head_pts = [pts[P[n]] for n in HEAD_POINTS if visible(n)]
        if len(head_pts) >= 2:
            hp = np.array(head_pts)
            cx, cy = hp.mean(axis=0)
            spread = float(np.max(np.ptp(hp, axis=0)))
            side = spread * 2.6
            if visible("left_shoulder") and visible("right_shoulder"):
                side = max(side, float(np.linalg.norm(ls - rs)) * 0.8)
            res.head_region = (float(cx), float(cy), max(side, 40.0))

        # Hands, and hands at the ear or mouth. Distances are relative to head size, so they
        # hold at any distance from the camera.
        res.hand_points = [tuple(pts[P[n]]) for n in HAND_POINTS if visible(n, margin=0.02)]
        head_size = None
        if visible("left_ear") and visible("right_ear"):
            head_size = float(np.linalg.norm(pts[P["left_ear"]] - pts[P["right_ear"]]))
        elif visible("left_eye") and visible("right_eye"):
            head_size = float(np.linalg.norm(pts[P["left_eye"]] - pts[P["right_eye"]])) * 2.5
        if head_size and head_size > 4 and res.hand_points:
            hands = np.array(res.hand_points)
            ears = [pts[P[n]] for n in ("left_ear", "right_ear") if visible(n, margin=0.02)]
            if ears:
                d_ear = min(float(np.min(np.linalg.norm(hands - e, axis=1))) for e in ears)
                res.hand_at_ear = d_ear <= self.signals.hand_ear_distance * head_size
            if visible("mouth_left") and visible("mouth_right"):
                mouth = (pts[P["mouth_left"]] + pts[P["mouth_right"]]) / 2.0
                d_mouth = float(np.min(np.linalg.norm(hands - mouth, axis=1)))
                res.hand_at_mouth = d_mouth <= self.signals.hand_mouth_distance * head_size

        # Head inside the image
        if visible("nose"):
            mx, my = w * 0.03, h * 0.03
            res.in_frame = mx <= nose[0] <= w - mx and my <= nose[1] <= h - my
        else:
            res.in_frame = False

        # Shoulders
        res.shoulders_visible = visible("left_shoulder") and visible("right_shoulder")
        if res.shoulders_visible:
            d = rs - ls
            res.shoulder_width_px = float(np.linalg.norm(d))
            # Fold the tilt into (-90, 90] so that left/right labelling does not matter.
            tilt = math.degrees(math.atan2(d[1], d[0]))
            if tilt > 90:
                tilt -= 180
            elif tilt <= -90:
                tilt += 180
            res.shoulder_tilt_deg = float(tilt)
            res.head_to_shoulder_dist = float((ls[1] + rs[1]) / 2.0 - nose[1])
            if res.shoulder_width_px > 1e-3:
                res.head_drop_ratio = res.head_to_shoulder_dist / res.shoulder_width_px
        return res

    def _mock_result(self, frame_bgr: np.ndarray) -> PoseResult:
        h, w = frame_bgr.shape[:2]
        res = PoseResult()
        if frame_bgr.size > 0 and float(np.mean(frame_bgr)) > 5.0:
            res.pose_detected = True
            res.shoulders_visible = True
            res.shoulder_width_px = 0.35 * w
            res.shoulder_tilt_deg = 1.0
            res.head_to_shoulder_dist = 0.2 * w
            res.head_drop_ratio = 0.57
            res.in_frame = True
            res.head_region = (w / 2.0, h * 0.4, 0.3 * w)
        else:
            res.in_frame = False
            res.posture_status = "OUT_OF_FRAME"
            res.is_upright = False
        return res
