"""Configuration for detectors, calibration, alert thresholds, hardware and reporting."""

import os
from dataclasses import dataclass, field
from typing import Dict, List

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")


@dataclass
class HardwareConfig:
    # Device for the object detectors: "auto", "mps", "cuda" or "cpu".
    device: str = "auto"
    # Run MediaPipe on its GPU delegate. Disabled by default: with mediapipe 1.4 on macOS
    # the delegate leaks about 25 MB of Metal memory per frame, which exhausts the GPU within
    # minutes and makes the object detectors fail. The face and pose models are fast on CPU.
    mediapipe_gpu: bool = False
    enable_half_precision: bool = True  # FP16 inference (only applied on CUDA)


@dataclass
class CameraConfig:
    # Requested capture resolution. Higher resolution keeps distant faces large enough to analyse.
    width: int = 1280
    height: int = 720
    # Vertical field of view assumed by MediaPipe's face-geometry module. 3D positions and
    # angles are expressed in this camera model.
    vertical_fov_deg: float = 63.0


@dataclass
class YOLOConfig:
    """Object detection: COCO classes plus an open-vocabulary model for the rest."""

    # Downloaded to this path on first use.
    model_name: str = os.path.join(MODELS_DIR, "yolo11s.pt")
    confidence_threshold: float = 0.30  # minimum for people; objects use label_thresholds
    iou_threshold: float = 0.45
    # COCO class IDs: person, tv/monitor, laptop, cell phone, book
    target_classes: List[int] = field(default_factory=lambda: [0, 62, 63, 67, 73])
    person_class_id: int = 0
    # Additional people must be at least this confident and cover at least this fraction of
    # the frame, which filters out posters and distant background detections.
    extra_person_min_confidence: float = 0.50
    extra_person_min_area_ratio: float = 0.01
    # A person partly visible at the frame edge is held to a lower confidence bar.
    edge_person_min_confidence: float = 0.35
    edge_margin_fraction: float = 0.02
    run_every_n_frames: int = 2

    # Zoom pass: detection on an upscaled crop around the candidate, where phones and notes
    # usually are. Runs on frames 1, 5, 9, ...
    candidate_zoom_enabled: bool = True
    candidate_zoom_every_n_frames: int = 4
    candidate_zoom_size_px: int = 640

    # YOLO-World with the interview vocabulary embedded, for objects COCO does not cover.
    # Runs on frames 3, 7, 11, ... so it never coincides with the zoom pass.
    # Rebuild with tools/build_object_vocabulary.py.
    open_vocab_enabled: bool = True
    open_vocab_model: str = os.path.join(MODELS_DIR, "interview_objects_world.pt")
    open_vocab_every_n_frames: int = 4
    open_vocab_floor: float = 0.15
    # Detections between this fraction of a label's threshold and the threshold are kept as
    # "weak": they can confirm room-baseline objects but never raise an alert.
    weak_detection_fraction: float = 0.6

    # Minimum confidence per normalised label. Open-vocabulary scores run lower than COCO's.
    label_thresholds: Dict[str, float] = field(
        default_factory=lambda: {
            # Phones: 81% recall at 0.25 (73% at 0.35) on 59 close-up COCO photos, with a false
            # phone in 1.5% of 200 phone-free photos.
            "cell phone": 0.25,
            "laptop": 0.45,
            "monitor": 0.45,
            "book": 0.30,
            "tablet": 0.30,
            "earbuds": 0.25,
            "headphones": 0.35,
            "smartwatch": 0.30,
            "notebook": 0.30,
            "paper document": 0.30,
            "sticky note": 0.30,
            "calculator": 0.30,
        }
    )


@dataclass
class ObjectPolicyConfig:
    """How detected objects map to alerts.

    Objects present and static during the first `environment_scan_seconds` are recorded as
    part of the room and only alert once they are moved or handled. Phones always alert.
    """

    label_categories: Dict[str, str] = field(
        default_factory=lambda: {
            "cell phone": "PHONE",
            "laptop": "SCREEN",
            "monitor": "SCREEN",
            "tablet": "SCREEN",
            "book": "MATERIAL",
            "notebook": "MATERIAL",
            "paper document": "MATERIAL",
            "sticky note": "MATERIAL",
            "earbuds": "AUDIO",
            "headphones": "AUDIO",
            "smartwatch": "DEVICE",
            "calculator": "DEVICE",
        }
    )
    # Recorded in the report but never alerted on.
    allowed_labels: List[str] = field(default_factory=lambda: ["headphones"])
    # Alert even when present from the start of the session.
    always_alert_categories: List[str] = field(default_factory=lambda: ["PHONE"])
    phone_min_hits: int = 2
    # Open mouths are a common false phone. A phone box lying mostly inside the face is
    # ignored unless the detector is confident; a phone held to the ear overlaps it only partly.
    phone_in_face_fraction: float = 0.6
    phone_in_face_min_confidence: float = 0.5
    environment_scan_seconds: float = 6.0
    # A room object is in use once it moves by this fraction of its size, or a hand comes
    # within hand_proximity object diagonals of it.
    moved_fraction: float = 0.5
    hand_proximity: float = 0.6
    in_use_hold_seconds: float = 3.0
    # Detection passes a new object must appear in before it can alert.
    min_track_hits: int = 2
    # Screens and paper only alert inside the candidate's reach: the person box widened by
    # this fraction of its width on each side and extended to the bottom of the frame.
    reach_zone_margin: float = 0.6
    reach_gated_categories: List[str] = field(default_factory=lambda: ["SCREEN", "MATERIAL"])
    track_timeout_seconds: float = 2.0


@dataclass
class BehaviorSignalsConfig:
    """Behavioural cues that suggest outside help even when no object is visible."""

    # Repeated glances in one direction. Downward glances need fewer repeats because a phone
    # or notes in the lap can only be read that way.
    glance_min_seconds: float = 0.6
    glance_window_seconds: float = 60.0
    glance_count_threshold: int = 4
    down_glance_count_threshold: int = 3
    # Hand at the ear or over the mouth, in multiples of the ear-to-ear distance.
    hand_ear_distance: float = 0.55
    hand_mouth_distance: float = 0.45
    # Speech: variability of the jawOpen blendshape over a short window.
    speech_window_seconds: float = 1.5
    speech_jaw_std: float = 0.05
    speech_jaw_max: float = 0.12
    # Covered lens: a dark or near-uniform frame.
    blocked_max_brightness: float = 18.0
    blocked_max_contrast: float = 4.0


@dataclass
class FaceMeshConfig:
    model_path: str = os.path.join(MODELS_DIR, "face_landmarker.task")
    model_url: str = (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/latest/face_landmarker.task"
    )
    max_num_faces: int = 2
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    # Landmarks are measured on an upscaled crop around the head. Faces whose outer eye
    # corners are closer than roi_trigger_iod_px are reported as "far mode".
    roi_trigger_iod_px: float = 45.0
    roi_target_size_px: int = 384
    roi_padding: float = 1.6  # crop side as a multiple of head size
    roi_track_timeout_s: float = 0.6
    # Full-frame search interval while tracking, to count faces and re-acquire.
    full_frame_every_n: int = 6


@dataclass
class PoseConfig:
    model_path: str = os.path.join(MODELS_DIR, "pose_landmarker_lite.task")
    model_url: str = (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
    )
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    min_landmark_visibility: float = 0.5


@dataclass
class IdentityConfig:
    """Candidate swap and ID photo checks with OpenCV's YuNet detector and SFace embeddings."""

    enabled: bool = True
    detector_path: str = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
    detector_url: str = (
        "https://github.com/opencv/opencv_zoo/raw/main/models/" "face_detection_yunet/face_detection_yunet_2023mar.onnx"
    )
    recognizer_path: str = os.path.join(MODELS_DIR, "face_recognition_sface_2021dec.onnx")
    recognizer_url: str = "https://github.com/opencv/opencv_zoo/raw/main/models/" "face_recognition_sface_2021dec.onnx"
    check_every_seconds: float = 1.0
    enroll_samples: int = 5
    gallery_size: int = 12  # enrolled views, for lighting and pose variety
    # Cosine similarity. SFace's published operating point is 0.363.
    match_threshold: float = 0.363
    mismatch_threshold: float = 0.30  # applied to the median of the last rolling_checks
    rolling_checks: int = 3
    # Turned faces score lower even for the same person, so only a clearly different face
    # counts as evidence there.
    non_frontal_mismatch_threshold: float = 0.15
    # Once enough checks have been made, the cut-off becomes the candidate's own median
    # similarity minus personal_margin, clamped to [mismatch_threshold, personal_max_threshold].
    personal_margin: float = 0.35
    personal_max_threshold: float = 0.55
    release_margin: float = 0.10  # hysteresis before a mismatch clears
    min_face_px: int = 60


@dataclass
class FeedIntegrityConfig:
    """Liveness and environment checks computed from the video signal."""

    # Frozen feed: the 64x64 face thumbnail stays unchanged.
    frozen_max_diff: float = 0.15
    frozen_seconds: float = 2.0
    # Looped video: frames repeat an earlier stretch at a constant time offset while the
    # face is moving (a still candidate is not a loop).
    loop_sample_hz: float = 4.0
    loop_history_seconds: float = 120.0
    loop_min_offset_seconds: float = 3.0
    loop_max_diff: float = 0.25
    loop_min_motion: float = 1.0
    loop_seconds: float = 3.0
    # No blinking. A sudden partial lid dip counts as a blink, since at webcam frame rates
    # most blinks fall between frames.
    no_blink_seconds: float = 60.0
    blink_dip: float = 0.2
    # Camera moved: most textured background tiles, with the person masked out, stop
    # correlating with the reference image.
    moved_min_correlation: float = 0.5
    moved_changed_fraction: float = 0.7
    moved_min_tiles: int = 6
    moved_seconds: float = 2.5
    # Minimum grey-level standard deviation for a tile to be judged; plain walls are skipped.
    moved_min_texture: float = 4.0
    # Screen glow: the face brightens relative to the room while the room stays steady.
    # The baseline is taken after the camera's auto-exposure has settled.
    glow_ratio_jump: float = 0.35
    glow_face_rise: float = 0.20
    glow_room_max_change: float = 0.10
    glow_warmup_seconds: float = 5.0
    glow_seconds: float = 2.0
    # Matched case-insensitively against camera device names.
    virtual_camera_keywords: List[str] = field(
        default_factory=lambda: [
            "obs",
            "virtual",
            "mmhmm",
            "snap camera",
            "manycam",
            "xsplit",
            "camtwist",
            "ndi",
            "e2esoft",
            "splitcam",
            "youcam",
            "droidcam",
            "epoccam",
            "iriun",
            "camo",
        ]
    )


@dataclass
class GazePatternConfig:
    """Hidden-help patterns in gaze and hand behaviour."""

    # Reading: a slow drift along a line followed by a fast return sweep, repeated.
    reading_min_eye_reliability: float = 0.7
    reading_min_sweep_deg: float = 6.0
    # Lines on a phone or notes are narrower, so smaller sweeps count while the eyes are down.
    reading_min_sweep_eyes_down_deg: float = 3.5
    reading_max_sweep_seconds: float = 0.25
    reading_min_drift_seconds: float = 0.5
    reading_window_seconds: float = 12.0
    reading_min_lines: int = 3
    # Off-screen fixation: total time spent looking at the same off-screen spot.
    fixation_radius_deg: float = 8.0
    fixation_window_seconds: float = 120.0
    fixation_total_seconds: float = 12.0
    fixation_min_episodes: int = 2
    # Lap activity: a hand leaves through the bottom of the frame, then the candidate looks down.
    lap_bottom_fraction: float = 0.8
    lap_min_seconds: float = 1.0
    lap_window_seconds: float = 90.0
    lap_count_threshold: int = 3


@dataclass
class CalibrationConfig:
    """Adaptation to camera placement and seating distance.

    During the first seconds, and on every recalibration, the system learns where the
    candidate's screen is relative to the camera from their natural gaze. Each frame is then
    judged against that location, so an off-centre camera does not read as looking away and
    changes in distance or position are compensated geometrically.
    """

    calibration_seconds: float = 3.0
    max_calibration_seconds: float = 10.0  # accept the best estimate after this long
    min_samples: int = 20
    # Median absolute deviation of gaze required to finish early.
    max_stable_spread_deg: float = 7.0

    # Slow drift tracking after calibration, fed only by clearly on-screen frames.
    adaptation_time_constant_s: float = 45.0
    adaptation_core_fraction: float = 0.5
    # Limit on how far drift tracking may move the baseline, so repeated glances down cannot
    # gradually make looking down the norm.
    max_adaptation_drift_deg: float = 6.0
    # Automatic recalibrations that move the screen direction further than this are rejected,
    # as the candidate was probably not looking at the screen. Manual ones are always accepted.
    auto_recalibration_max_change_deg: float = 15.0
    # Eyes-down detection, relative to the candidate's on-screen baseline. Triggers on a
    # large eyeLookDown rise, a smaller rise combined with lowered lids or a narrower eye
    # opening, or eyes that appear closed for longer than a blink (seen from a camera above
    # the screen, eyes looking at the lap look almost shut). Smiling also narrows the eyes but
    # does not raise eyeLookDown.
    eyes_down_look_rise: float = 0.22
    eyes_down_combined_look_rise: float = 0.10
    eyes_down_combined_lid_rise: float = 0.12
    eyes_down_open_ratio: float = 0.78
    eyes_down_closed_seconds: float = 1.0
    eyes_down_min_seconds: float = 0.5

    # When the geometric screen model is unusable (camera nearly perpendicular to the screen
    # plane), angular baselines are used instead, and a large change in distance or position
    # triggers recalibration.
    recalibrate_on_distance_ratio: float = 1.35
    recalibrate_on_shift_fraction: float = 0.20
    setup_change_hold_seconds: float = 2.5

    # Eye gaze weight falls off between these eye spans (full-frame pixels); below the far
    # value only head pose is used.
    eye_reliable_iod_near_px: float = 50.0
    eye_reliable_iod_far_px: float = 18.0
    # Fractional widening of angle thresholds for distant faces.
    far_threshold_boost: float = 0.5
    # Per-frame EMA factor for near and far faces.
    smoothing_alpha_near: float = 0.55
    smoothing_alpha_far: float = 0.25


@dataclass
class ThresholdsConfig:
    # Angles are deviations from the calibrated screen direction.
    # Combined gaze (head and eyes)
    gaze_yaw_threshold_deg: float = 24.0
    gaze_pitch_up_deg: float = 18.0
    gaze_pitch_down_deg: float = 22.0
    # Head orientation alone; looser, since the eyes can compensate for a turned head.
    head_yaw_threshold_deg: float = 32.0
    head_pitch_up_deg: float = 25.0
    head_pitch_down_deg: float = 28.0
    head_roll_threshold_deg: float = 25.0

    # Eye closure: blink blendshape score, or eye aspect ratio as a fallback.
    eye_closed_blink_score: float = 0.55
    eye_closed_ear_threshold: float = 0.18

    # Posture, relative to the calibrated baseline.
    shoulder_tilt_threshold_deg: float = 14.0
    posture_slouch_drop_ratio: float = 0.18

    # How long a condition must hold before its alert opens.
    absent_alert_seconds: float = 2.0
    multiple_faces_alert_seconds: float = 1.0
    phone_detected_alert_seconds: float = 0.5
    prolonged_looking_away_seconds: float = 3.5
    looking_down_alert_seconds: float = 2.5
    object_alert_seconds: float = 1.0
    face_hidden_alert_seconds: float = 3.0
    hand_at_ear_alert_seconds: float = 2.5
    mouth_covered_alert_seconds: float = 5.0
    speaking_away_alert_seconds: float = 2.0
    camera_blocked_alert_seconds: float = 1.5
    # How long it must be absent before the alert closes.
    alert_release_seconds: float = 0.8


@dataclass
class AnalyticsConfig:
    smoothing_window_frames: int = 15
    attention_weights: dict = field(
        default_factory=lambda: {
            "head_centered": 0.35,
            "gaze_screen": 0.35,
            "posture_upright": 0.20,
            "phone_free": 0.10,
        }
    )


@dataclass
class SystemConfig:
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    yolo: YOLOConfig = field(default_factory=YOLOConfig)
    facemesh: FaceMeshConfig = field(default_factory=FaceMeshConfig)
    pose: PoseConfig = field(default_factory=PoseConfig)
    objects: ObjectPolicyConfig = field(default_factory=ObjectPolicyConfig)
    signals: BehaviorSignalsConfig = field(default_factory=BehaviorSignalsConfig)
    identity: IdentityConfig = field(default_factory=IdentityConfig)
    feed: FeedIntegrityConfig = field(default_factory=FeedIntegrityConfig)
    gaze_patterns: GazePatternConfig = field(default_factory=GazePatternConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    thresholds: ThresholdsConfig = field(default_factory=ThresholdsConfig)
    analytics: AnalyticsConfig = field(default_factory=AnalyticsConfig)
    report_output_dir: str = os.path.join(PROJECT_ROOT, "reports")
    auto_download_models: bool = True
    # Synthetic detectors for the demo and tests. Never enabled as a fallback: if the real
    # models fail to load, the pipeline raises an error.
    mock_detectors: bool = False


def default_config() -> SystemConfig:
    """Return a new configuration with default values."""
    return SystemConfig()
