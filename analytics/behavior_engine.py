"""Turns per-frame observations into an attention score and a timeline of alerts.

Alerts are debounced: a condition must hold for its onset time before an alert opens and
be clear for `alert_release_seconds` before it closes, so single-frame detector noise never
becomes an event. The session risk score is the sum of per-event points listed in
ALERT_SPECS, which keeps it explainable.
"""

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple, Union

import numpy as np

from config import AnalyticsConfig, BehaviorSignalsConfig, ThresholdsConfig
from detectors.face_gaze_estimator import FaceGazeResult
from detectors.pose_estimator import PoseResult
from detectors.yolo_detector import YOLOResult
from .calibration import CalibratedObservation, CalibrationSummary
from .object_monitor import EnvironmentItem, ObjectSignals


@dataclass
class AlertEvent:
    alert_type: str
    severity: str  # "WARNING" or "CRITICAL"
    start_timestamp: float
    end_timestamp: Optional[float] = None
    duration_seconds: float = 0.0
    description: str = ""


@dataclass
class FrameAnalysis:
    frame_index: int
    timestamp: float
    candidate_present: bool
    multiple_people: bool
    people_count: int
    phone_present: bool
    is_facing_screen: bool
    is_looking_at_screen: bool
    is_posture_upright: bool
    attention_score: float  # 0 to 100
    calibrating: bool = False
    active_alerts: List[str] = field(default_factory=list)


@dataclass
class SessionMetrics:
    session_start_timestamp: float = 0.0
    total_duration_seconds: float = 0.0
    total_frames_processed: int = 0
    evaluated_frames: int = 0  # frames where focus could be judged
    candidate_presence_percentage: float = 100.0
    screen_focus_percentage: float = 100.0
    posture_upright_percentage: float = 100.0
    average_attention_score: float = 100.0
    phone_detection_duration_seconds: float = 0.0
    multiple_people_duration_seconds: float = 0.0
    candidate_absence_duration_seconds: float = 0.0
    prolonged_looking_away_count: int = 0
    integrity_risk_level: str = "LOW"  # "LOW", "MODERATE" or "HIGH"
    risk_score: float = 0.0
    risk_breakdown: Dict[str, float] = field(default_factory=dict)
    alert_counts: Dict[str, int] = field(default_factory=dict)
    alerts: List[AlertEvent] = field(default_factory=list)
    calibration: CalibrationSummary = field(default_factory=CalibrationSummary)
    environment: List[EnvironmentItem] = field(default_factory=list)
    average_distance_cm: float = 0.0
    identity: Dict[str, Any] = field(default_factory=dict)
    system_health: Dict[str, Any] = field(default_factory=dict)


class DebouncedCondition:
    """A per-frame boolean with an onset delay and a release delay."""

    def __init__(self, on_seconds: float, off_seconds: float):
        self.on_seconds = on_seconds
        self.off_seconds = off_seconds
        self.active = False
        self.raw_since: Optional[float] = None  # when the raw condition last became true
        self.clear_since: Optional[float] = None  # when it last became false while active
        self.onset: Optional[float] = None  # start of the current active episode

    def update(self, raw: bool, t: float) -> bool:
        if raw:
            self.clear_since = None
            if self.raw_since is None:
                self.raw_since = t
            if not self.active and t - self.raw_since >= self.on_seconds:
                self.active = True
                self.onset = self.raw_since
        else:
            self.raw_since = None
            if self.active:
                if self.clear_since is None:
                    self.clear_since = t
                if t - self.clear_since >= self.off_seconds:
                    self.active = False
        return self.active


# Alert type -> (severity, overlay label, risk points per event, onset). The onset is either
# seconds or the name of a ThresholdsConfig attribute. Alerts with a zero onset come from
# monitors that already require the condition to persist.
ALERT_SPECS: Dict[str, Tuple[str, str, float, Union[str, float]]] = {
    "PHONE_DETECTED": ("CRITICAL", "PHONE", 35, "phone_detected_alert_seconds"),
    "MULTIPLE_PEOPLE": ("CRITICAL", "MULTIPLE PEOPLE", 35, "multiple_faces_alert_seconds"),
    "CAMERA_BLOCKED": ("CRITICAL", "CAMERA BLOCKED", 30, "camera_blocked_alert_seconds"),
    "CANDIDATE_ABSENT": ("CRITICAL", "CANDIDATE ABSENT", 10, "absent_alert_seconds"),
    "AUDIO_DEVICE": ("WARNING", "EARBUDS/AUDIO", 25, "object_alert_seconds"),
    "SECONDARY_SCREEN": ("WARNING", "EXTRA SCREEN", 20, "object_alert_seconds"),
    "REFERENCE_MATERIAL": ("WARNING", "NOTES/BOOK", 20, "object_alert_seconds"),
    "ELECTRONIC_DEVICE": ("WARNING", "DEVICE", 15, "object_alert_seconds"),
    "HAND_AT_EAR": ("WARNING", "HAND AT EAR", 15, "hand_at_ear_alert_seconds"),
    "SPEAKING_WHILE_LOOKING_AWAY": ("WARNING", "TALKING OFF-SCREEN", 15, "speaking_away_alert_seconds"),
    "REPEATED_GLANCES": ("WARNING", "REPEATED GLANCES", 15, "prolonged_looking_away_seconds"),
    "MOUTH_COVERED": ("WARNING", "MOUTH COVERED", 8, "mouth_covered_alert_seconds"),
    "FACE_NOT_VISIBLE": ("WARNING", "FACE HIDDEN", 8, "face_hidden_alert_seconds"),
    "PROLONGED_LOOKING_AWAY": ("WARNING", "LOOKING AWAY", 5, "prolonged_looking_away_seconds"),
    "LOOKING_DOWN": ("WARNING", "LOOKING DOWN", 10, "looking_down_alert_seconds"),
    # Identity and feed integrity
    "IDENTITY_MISMATCH": ("CRITICAL", "DIFFERENT PERSON", 40, 0.0),
    "ID_PHOTO_MISMATCH": ("CRITICAL", "ID MISMATCH", 40, 0.0),
    "LOOPED_FEED": ("CRITICAL", "LOOPED VIDEO", 40, 0.0),
    "FROZEN_FEED": ("CRITICAL", "FROZEN VIDEO", 35, 0.0),
    "PERSON_AT_EDGE": ("CRITICAL", "PERSON AT EDGE", 30, 0.5),
    "VIRTUAL_CAMERA": ("WARNING", "VIRTUAL CAMERA", 10, 0.0),
    "NO_BLINKING": ("WARNING", "NO BLINKING", 15, 0.0),
    "CAMERA_MOVED": ("WARNING", "CAMERA MOVED", 15, 0.0),
    "SCREEN_GLOW": ("WARNING", "SCREEN GLOW", 10, 0.0),
    # Hidden-help patterns
    "OFFSCREEN_FIXATION": ("WARNING", "OFF-SCREEN FOCUS", 20, 0.0),
    "LAP_ACTIVITY": ("WARNING", "HANDS IN LAP", 20, 0.0),
    "READING_PATTERN": ("WARNING", "READING", 15, 0.0),
}

# One-off findings recorded with record_instant() rather than conditions that persist.
INSTANT_ALERTS = {"ID_PHOTO_MISMATCH", "VIRTUAL_CAMERA"}

STATIC_DESCRIPTIONS = {
    "MULTIPLE_PEOPLE": "More than one person in view",
    "CAMERA_BLOCKED": "Camera covered or video feed obstructed",
    "CANDIDATE_ABSENT": "Candidate absent or outside camera view",
    "HAND_AT_EAR": "Hand held at ear - possible phone call or earpiece",
    "MOUTH_COVERED": "Hand covering mouth for an extended time - possible whispering",
    "SPEAKING_WHILE_LOOKING_AWAY": "Candidate talking while looking away from the screen",
    "FACE_NOT_VISIBLE": "Candidate in view but face hidden or turned away",
    "LOOKING_DOWN": "Looking down below the screen - possible phone or notes in the lap",
}

RISK_HIGH_SCORE = 50.0
RISK_MODERATE_SCORE = 15.0
MAX_SCORED_EVENTS_PER_TYPE = 3


class BehaviorEngine:
    def __init__(
        self,
        analytics_cfg: AnalyticsConfig,
        thresh_cfg: ThresholdsConfig,
        signals_cfg: Optional[BehaviorSignalsConfig] = None,
    ):
        self.cfg = analytics_cfg
        self.thresh = thresh_cfg
        self.signals_cfg = signals_cfg or BehaviorSignalsConfig()
        self.attention_history = deque(maxlen=analytics_cfg.smoothing_window_frames)

        self.frame_count = 0
        self.start_time: Optional[float] = None
        self.current_time: Optional[float] = None

        self.presence_frames = 0
        self.evaluated_frames = 0
        self.screen_focus_frames = 0
        self.upright_frames = 0
        self.sum_attention_score = 0.0
        self._distance_sum = 0.0
        self._distance_n = 0

        release = thresh_cfg.alert_release_seconds
        self.conditions: Dict[str, DebouncedCondition] = {
            k: DebouncedCondition(
                spec[3] if isinstance(spec[3], (int, float)) else getattr(thresh_cfg, spec[3]), release
            )
            for k, spec in ALERT_SPECS.items()
            if k not in INSTANT_ALERTS
        }
        # Already a count over a time window, so it needs no onset delay.
        self.conditions["REPEATED_GLANCES"] = DebouncedCondition(0.0, release)
        self.active_alert_events: Dict[str, AlertEvent] = {}
        self.all_completed_alerts: List[AlertEvent] = []
        self.prolonged_looking_away_counter = 0
        self._descriptions: Dict[str, str] = {}

        # Glance pattern state
        self._away_dir: Optional[str] = None
        self._away_start: Optional[float] = None
        self._glances: Deque[Tuple[float, str]] = deque()
        # Speech state
        self._jaw: Deque[Tuple[float, float]] = deque()

    def _update_glances(self, away_dir: Optional[str], t: float) -> Tuple[bool, str]:
        """Count look-away episodes per direction within the glance window."""
        sc = self.signals_cfg
        if away_dir != self._away_dir:
            if self._away_dir is not None and self._away_start is not None:
                if t - self._away_start >= sc.glance_min_seconds:
                    self._glances.append((t, self._away_dir))
            self._away_dir = away_dir
            self._away_start = t if away_dir is not None else None
        while self._glances and t - self._glances[0][0] > sc.glance_window_seconds:
            self._glances.popleft()
        counts: Dict[str, int] = {}
        for _, d in self._glances:
            counts[d] = counts.get(d, 0) + 1
        if counts:

            def needed(d):
                return sc.down_glance_count_threshold if d == "DOWN" else sc.glance_count_threshold

            direction, n = max(counts.items(), key=lambda kv: kv[1] - needed(kv[0]))
            if n >= needed(direction):
                hint = {"DOWN": "possible notes/phone below the screen", "UP": "possible notes above the screen"}.get(
                    direction, "possible second screen or person off-camera"
                )
                return True, (
                    f"Repeated glances {direction.lower()} ({n} in the last "
                    f"{sc.glance_window_seconds:.0f}s) - {hint}"
                )
        return False, ""

    def _is_talking(self, face: FaceGazeResult, t: float) -> bool:
        sc = self.signals_cfg
        if face.face_detected:
            self._jaw.append((t, face.mouth_open))
        while self._jaw and t - self._jaw[0][0] > sc.speech_window_seconds:
            self._jaw.popleft()
        if len(self._jaw) < 5:
            return False
        vals = np.array([v for _, v in self._jaw])
        return float(vals.std()) >= sc.speech_jaw_std and float(vals.max()) >= sc.speech_jaw_max

    def process_frame(
        self,
        yolo_res: YOLOResult,
        face_res: FaceGazeResult,
        pose_res: PoseResult,
        timestamp: Optional[float] = None,
        calib: Optional[CalibratedObservation] = None,
        object_signals: Optional[ObjectSignals] = None,
        camera_blocked: bool = False,
        extra_signals: Optional[Dict[str, str]] = None,
    ) -> FrameAnalysis:
        """Update all alert conditions for one frame.

        `extra_signals` maps alert types that are true this frame to their descriptions; it
        carries the identity, feed-integrity and gaze-pattern monitors' findings.
        """
        if timestamp is None:
            timestamp = time.time()
        if self.start_time is None:
            self.start_time = timestamp
        self.current_time = timestamp
        self.frame_count += 1

        # 1. Presence
        candidate_present = yolo_res.total_people_count > 0 or face_res.face_detected or pose_res.pose_detected
        people_count = max(yolo_res.total_people_count, face_res.num_faces)
        multiple_people = people_count > 1
        if object_signals is None:  # no object monitor: take phones directly from the detector
            object_signals = ObjectSignals()
            if yolo_res.phone_detected:
                object_signals.active["PHONE_DETECTED"] = "Mobile phone in view"
        phone_present = "PHONE_DETECTED" in object_signals.active

        # 2. Focus and posture. While calibrating, focus is unknown rather than good or bad.
        if calib is not None:
            facing, gaze_ok = calib.is_facing_screen, calib.is_looking_at_screen
            upright = calib.is_upright
            calibrating = calib.status != "CALIBRATED"
        else:
            facing = face_res.head_pose.is_facing_screen if face_res.face_detected else None
            gaze_ok = face_res.gaze.is_looking_at_screen if face_res.face_detected else None
            upright = pose_res.is_upright if pose_res.pose_detected else True
            calibrating = False
        judged = face_res.face_detected and facing is not None and gaze_ok is not None
        focused = judged and facing and gaze_ok
        face_hidden = candidate_present and not face_res.face_detected and not camera_blocked

        # 3. Attention score; a hidden face counts as not attending
        if not candidate_present:
            instant = 0.0
        else:
            w = self.cfg.attention_weights
            unknown = not judged and not face_hidden
            head_val = 1.0 if (unknown or (judged and facing)) else 0.0
            gaze_val = 1.0 if (unknown or (judged and gaze_ok)) else 0.0
            posture_val = 1.0 if upright else 0.5
            phone_val = 0.0 if phone_present else 1.0
            instant = 100.0 * (
                w["head_centered"] * head_val
                + w["gaze_screen"] * gaze_val
                + w["posture_upright"] * posture_val
                + w["phone_free"] * phone_val
            )
        self.attention_history.append(instant)
        smoothed = float(np.mean(self.attention_history))

        # 4. Cumulative metrics
        if candidate_present:
            self.presence_frames += 1
        if judged:
            self.evaluated_frames += 1
            if focused:
                self.screen_focus_frames += 1
        if upright:
            self.upright_frames += 1
        self.sum_attention_score += smoothed
        if face_res.face_detected and face_res.distance_cm > 0:
            self._distance_sum += face_res.distance_cm
            self._distance_n += 1

        # 5. Behavioural signals
        looking_away = judged and not focused
        away_dir = None
        if looking_away:
            away_dir = calib.gaze_direction if calib is not None and calib.gaze_direction != "CENTER" else "AWAY"
        glances, glance_desc = self._update_glances(away_dir, timestamp)
        talking = self._is_talking(face_res, timestamp)

        raw: Dict[str, bool] = {k: False for k in ALERT_SPECS}
        raw.update(
            {
                "MULTIPLE_PEOPLE": multiple_people,
                "CAMERA_BLOCKED": camera_blocked,
                "CANDIDATE_ABSENT": not candidate_present and not camera_blocked,
                "HAND_AT_EAR": candidate_present and pose_res.hand_at_ear,
                "MOUTH_COVERED": candidate_present and pose_res.hand_at_mouth,
                "SPEAKING_WHILE_LOOKING_AWAY": looking_away and talking,
                "REPEATED_GLANCES": glances,
                "FACE_NOT_VISIBLE": face_hidden,
                "PROLONGED_LOOKING_AWAY": looking_away and away_dir != "DOWN",
                "LOOKING_DOWN": looking_away and away_dir == "DOWN",
            }
        )
        extra_signals = extra_signals or {}
        for alert_type in list(object_signals.active) + list(extra_signals):
            raw[alert_type] = True

        descriptions = dict(STATIC_DESCRIPTIONS)
        descriptions.update(object_signals.active)
        descriptions.update(extra_signals)
        descriptions["MULTIPLE_PEOPLE"] = f"More than one person in view ({people_count})"
        descriptions["PROLONGED_LOOKING_AWAY"] = (
            f"Looking away from the screen for > {self.thresh.prolonged_looking_away_seconds:.1f}s"
            + (f" ({away_dir.lower()})" if away_dir and away_dir != "AWAY" else "")
        )
        if glance_desc:
            descriptions["REPEATED_GLANCES"] = glance_desc

        # 6. Debounce and open or close events
        labels: List[str] = []
        for alert_type, cond in self.conditions.items():
            if raw[alert_type]:
                self._descriptions[alert_type] = descriptions.get(alert_type, alert_type)
            active = cond.update(raw[alert_type], timestamp)
            if active:
                labels.append(ALERT_SPECS[alert_type][1])
                if alert_type not in self.active_alert_events:
                    self._open_alert(alert_type, cond.onset)
            elif alert_type in self.active_alert_events:
                self._close_alert(alert_type, cond.clear_since or timestamp)

        return FrameAnalysis(
            frame_index=self.frame_count,
            timestamp=timestamp,
            candidate_present=candidate_present,
            multiple_people=multiple_people,
            people_count=people_count,
            phone_present=phone_present,
            is_facing_screen=bool(facing) if judged else True,
            is_looking_at_screen=bool(gaze_ok) if judged else True,
            is_posture_upright=upright,
            attention_score=smoothed,
            calibrating=calibrating,
            active_alerts=labels,
        )

    def record_instant(self, alert_type: str, description: str, timestamp: Optional[float] = None):
        """Record a one-off finding, such as an ID photo mismatch, as a zero-length event."""
        t = timestamp if timestamp is not None else (self.current_time or 0.0)
        if self.start_time is None:
            self.start_time = t
        self.all_completed_alerts.append(
            AlertEvent(
                alert_type=alert_type,
                severity=ALERT_SPECS[alert_type][0],
                start_timestamp=t,
                end_timestamp=t,
                duration_seconds=0.0,
                description=description,
            )
        )

    def _open_alert(self, alert_type: str, onset: float):
        if alert_type == "PROLONGED_LOOKING_AWAY":
            self.prolonged_looking_away_counter += 1
        self.active_alert_events[alert_type] = AlertEvent(
            alert_type=alert_type,
            severity=ALERT_SPECS[alert_type][0],
            start_timestamp=onset,
            description=self._descriptions.get(alert_type, alert_type),
        )

    def _close_alert(self, alert_type: str, timestamp: float):
        if alert_type in self.active_alert_events:
            ev = self.active_alert_events.pop(alert_type)
            ev.end_timestamp = timestamp
            ev.duration_seconds = max(0.0, timestamp - ev.start_timestamp)
            self.all_completed_alerts.append(ev)

    @staticmethod
    def score_risk(alerts: List[AlertEvent]) -> Tuple[float, Dict[str, float], str]:
        """Score a session: each event earns its type's points, scaled by up to 2x for events
        longer than 20 s, counting at most three events per type."""
        by_type: Dict[str, List[AlertEvent]] = {}
        for a in alerts:
            by_type.setdefault(a.alert_type, []).append(a)
        breakdown: Dict[str, float] = {}
        for kind, events in by_type.items():
            points = ALERT_SPECS.get(kind, ("", "", 5.0, ""))[2]
            top = sorted(events, key=lambda e: -e.duration_seconds)[:MAX_SCORED_EVENTS_PER_TYPE]
            breakdown[kind] = round(sum(points * (1.0 + min(e.duration_seconds / 20.0, 1.0)) for e in top), 1)
        score = round(sum(breakdown.values()), 1)
        level = "HIGH" if score >= RISK_HIGH_SCORE else ("MODERATE" if score >= RISK_MODERATE_SCORE else "LOW")
        return score, dict(sorted(breakdown.items(), key=lambda kv: -kv[1])), level

    def compile_session_metrics(
        self,
        calibration: Optional[CalibrationSummary] = None,
        environment: Optional[List[EnvironmentItem]] = None,
        identity: Optional[Dict[str, Any]] = None,
        system_health: Optional[Dict[str, Any]] = None,
    ) -> SessionMetrics:
        """Close any open alerts and summarise the session."""
        end_time = self.current_time if self.current_time is not None else time.time()
        start_time = self.start_time if self.start_time is not None else end_time
        total_duration = max(0.001, end_time - start_time)

        for k in list(self.active_alert_events.keys()):
            self._close_alert(k, end_time)
        alerts = sorted(self.all_completed_alerts, key=lambda a: a.start_timestamp)

        def total(kind: str) -> float:
            return sum(a.duration_seconds for a in alerts if a.alert_type == kind)

        counts: Dict[str, int] = {}
        for a in alerts:
            counts[a.alert_type] = counts.get(a.alert_type, 0) + 1
        score, breakdown, level = self.score_risk(alerts)
        frames = max(1, self.frame_count)

        return SessionMetrics(
            session_start_timestamp=float(start_time),
            total_duration_seconds=float(total_duration),
            total_frames_processed=self.frame_count,
            evaluated_frames=self.evaluated_frames,
            candidate_presence_percentage=100.0 * self.presence_frames / frames,
            screen_focus_percentage=(
                100.0 * self.screen_focus_frames / self.evaluated_frames if self.evaluated_frames else 0.0
            ),
            posture_upright_percentage=100.0 * self.upright_frames / frames,
            average_attention_score=self.sum_attention_score / frames,
            phone_detection_duration_seconds=float(total("PHONE_DETECTED")),
            multiple_people_duration_seconds=float(total("MULTIPLE_PEOPLE")),
            candidate_absence_duration_seconds=float(total("CANDIDATE_ABSENT")),
            prolonged_looking_away_count=self.prolonged_looking_away_counter,
            integrity_risk_level=level,
            risk_score=score,
            risk_breakdown=breakdown,
            alert_counts=counts,
            alerts=alerts,
            calibration=calibration or CalibrationSummary(),
            environment=list(environment or []),
            average_distance_cm=(self._distance_sum / self._distance_n) if self._distance_n else 0.0,
            identity=dict(identity or {}),
            system_health=dict(system_health or {}),
        )
