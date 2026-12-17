"""Tracks detected objects across frames and decides which ones should raise alerts.

* Objects present and static during the first seconds, such as a bookshelf or the
  candidate's own monitor, form the room baseline. They are listed once in the report
  and alert only when moved or handled.
* Objects that appear later alert once they have been seen in several detection passes,
  which filters out one-off false positives.
* Phones always alert; allowed labels such as headphones are only recorded.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from config import ObjectPolicyConfig
from detectors.yolo_detector import DetectionItem, box_iou

# Alert type raised by each object category.
CATEGORY_ALERTS = {
    "PHONE": "PHONE_DETECTED",
    "SCREEN": "SECONDARY_SCREEN",
    "MATERIAL": "REFERENCE_MATERIAL",
    "AUDIO": "AUDIO_DEVICE",
    "DEVICE": "ELECTRONIC_DEVICE",
}

CATEGORY_TEXT = {
    "PHONE": "Mobile phone in view",
    "SCREEN": "Additional screen/device in use",
    "MATERIAL": "Books, notes or papers in use",
    "AUDIO": "Earbuds/audio device visible",
    "DEVICE": "Electronic device (smartwatch/calculator) visible",
}


@dataclass
class ObjectTrack:
    track_id: int
    label: str
    category: str
    box: Tuple[float, float, float, float]
    start_center: Tuple[float, float]
    first_seen: float
    last_seen: float
    hits: int = 1
    strong_hits: int = 1  # detections at or above the label's alert threshold
    max_confidence: float = 0.0
    environment: bool = False  # part of the room baseline
    in_use_until: float = -1.0
    reason: str = ""

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def diagonal(self) -> float:
        x1, y1, x2, y2 = self.box
        return math.hypot(x2 - x1, y2 - y1)


@dataclass
class ObjectSignals:
    # Alert type -> description for each condition true this frame, before debouncing.
    active: Dict[str, str] = field(default_factory=dict)
    # Tracks flagged this frame, for the overlay.
    flagged_track_ids: List[int] = field(default_factory=list)


@dataclass
class EnvironmentItem:
    label: str
    count: int
    note: str


# Labels a detection pass may give to a phone.
PHONE_LOOKALIKES = ("book", "notebook", "tablet", "paper document", "sticky note")


class ObjectMonitor:
    """Maintains object tracks and the room baseline, and reports suspicious objects."""

    def __init__(self, cfg: ObjectPolicyConfig):
        self.cfg = cfg
        self.tracks: List[ObjectTrack] = []
        self._next_id = 1
        self._start: Optional[float] = None
        self._environment_log: Dict[int, ObjectTrack] = {}
        self._allowed_seen: Dict[str, int] = {}
        self._reach: Optional[Tuple[float, float, float, float]] = None

    def resolve_phone_overlaps(self, objects: Sequence[DetectionItem]) -> List[DetectionItem]:
        """Drop book, notebook or tablet detections that overlap a phone; they are the phone."""
        phones = [o.bbox_xyxy for o in objects if o.class_name == "cell phone" and not o.weak]
        if not phones:
            return list(objects)
        return [
            o
            for o in objects
            if not (o.class_name in PHONE_LOOKALIKES and any(box_iou(o.bbox_xyxy, p) >= 0.5 for p in phones))
        ]

    def drop_face_false_phones(self, objects: Sequence[DetectionItem], face_box) -> List[DetectionItem]:
        """Drop low-confidence phone detections that lie inside the face, usually an open mouth."""
        if face_box is None:
            return list(objects)
        fx1, fy1, fx2, fy2 = face_box
        fy2 += 0.25 * (fy2 - fy1)  # an open jaw extends below the face box
        kept = []
        for o in objects:
            if o.class_name == "cell phone" and o.confidence < self.cfg.phone_in_face_min_confidence:
                x1, y1, x2, y2 = o.bbox_xyxy
                inter = max(0.0, min(x2, fx2) - max(x1, fx1)) * max(0.0, min(y2, fy2) - max(y1, fy1))
                if inter >= self.cfg.phone_in_face_fraction * max(1e-6, (x2 - x1) * (y2 - y1)):
                    continue
            kept.append(o)
        return kept

    def update(
        self,
        objects: Sequence[DetectionItem],
        timestamp: float,
        hands: Sequence[Tuple[float, float]] = (),
        candidate_box: Optional[Tuple[float, float, float, float]] = None,
        frame_height: Optional[float] = None,
    ) -> ObjectSignals:
        if self._start is None:
            self._start = timestamp
        scanning = timestamp - self._start <= self.cfg.environment_scan_seconds
        self._reach = self._reach_zone(candidate_box, frame_height)

        self._associate(objects, timestamp, scanning)
        self.tracks = [t for t in self.tracks if timestamp - t.last_seen <= self.cfg.track_timeout_seconds]

        signals = ObjectSignals()
        # Passes run on different frames, so a phone that one pass calls a book gets a track of
        # its own. A look-alike track on top of a confirmed phone is that phone.
        phone_boxes = [t.box for t in self.tracks if t.category == "PHONE" and t.strong_hits >= self.cfg.phone_min_hits]
        for t in self.tracks:
            if t.label in self.cfg.allowed_labels:
                continue
            if t.label in PHONE_LOOKALIKES and any(box_iou(t.box, b) >= 0.5 for b in phone_boxes):
                continue
            suspicious, reason = self._is_suspicious(t, timestamp, hands, scanning)
            if not suspicious or timestamp - t.last_seen > 0.6:
                continue
            alert = CATEGORY_ALERTS.get(t.category)
            if alert is None:
                continue
            signals.flagged_track_ids.append(t.track_id)
            desc = f"{CATEGORY_TEXT[t.category]}: {t.label} ({reason})"
            if alert not in signals.active:
                signals.active[alert] = desc
        return signals

    def _associate(self, objects: Sequence[DetectionItem], t: float, scanning: bool):
        unmatched = list(self.tracks)
        for det in objects:
            category = self.cfg.label_categories.get(det.class_name)
            if category is None:
                continue
            best, best_score = None, 0.0
            for tr in unmatched:
                if tr.label != det.class_name:
                    continue
                iou = box_iou(tr.box, det.bbox_xyxy)
                near = math.dist(tr.center, det.center) < 0.5 * max(tr.diagonal, det.diagonal)
                score = iou if iou > 0.1 else (0.05 if near else 0.0)
                if score > best_score:
                    best, best_score = tr, score
            if best is None:
                best = self._revive_environment(det)
            if best is not None:
                if best in unmatched:
                    unmatched.remove(best)
                best.box = det.bbox_xyxy
                best.last_seen = t
                best.hits += 1
                if not det.weak:
                    best.strong_hits += 1
                best.max_confidence = max(best.max_confidence, det.confidence)
            elif det.weak and not scanning:
                continue  # weak detections may confirm existing tracks but never start one
            else:
                track = ObjectTrack(
                    track_id=self._next_id,
                    label=det.class_name,
                    category=category,
                    box=det.bbox_xyxy,
                    start_center=det.center,
                    first_seen=t,
                    last_seen=t,
                    max_confidence=det.confidence,
                    environment=scanning,
                    strong_hits=0 if det.weak else 1,
                )
                self._next_id += 1
                self.tracks.append(track)
                if det.class_name in self.cfg.allowed_labels:
                    self._allowed_seen[det.class_name] = self._allowed_seen.get(det.class_name, 0) + 1
                if scanning:
                    self._environment_log[track.track_id] = track

    def _revive_environment(self, det: DetectionItem) -> Optional[ObjectTrack]:
        """Restore the room-baseline track for an object that dropped out of detection."""
        for tr in self._environment_log.values():
            if tr.label == det.class_name and tr not in self.tracks and box_iou(tr.box, det.bbox_xyxy) > 0.3:
                self.tracks.append(tr)
                return tr
        return None

    def _reach_zone(self, box, frame_height):
        if box is None:
            return None
        x1, y1, x2, y2 = box
        m = self.cfg.reach_zone_margin * (x2 - x1)
        return (x1 - m, y1 - 0.1 * (y2 - y1), x2 + m, max(y2, frame_height or y2))

    def _in_reach(self, t: ObjectTrack, hands) -> bool:
        if any(self._near(t, h) for h in hands):
            return True
        if self._reach is None:
            return True  # without a candidate box it cannot be ruled out
        cx, cy = t.center
        x1, y1, x2, y2 = self._reach
        return x1 <= cx <= x2 and y1 <= cy <= y2

    def _is_suspicious(self, t: ObjectTrack, now: float, hands, scanning: bool) -> Tuple[bool, str]:
        if t.strong_hits == 0:
            return False, ""  # only ever seen below the alert threshold
        if t.category in self.cfg.always_alert_categories:
            return t.strong_hits >= self.cfg.phone_min_hits, "visible"
        if t.environment:
            moved = math.dist(t.center, t.start_center) > self.cfg.moved_fraction * max(t.diagonal, 1.0)
            touched = any(self._near(t, h) for h in hands)
            if moved:  # moved since the room scan: in use from now on
                t.environment = False
                t.reason = "picked up / moved"
                self._environment_log.pop(t.track_id, None)
                return True, t.reason
            if touched:
                t.in_use_until = now + self.cfg.in_use_hold_seconds
            if now <= t.in_use_until:
                return True, "in candidate's hand"
            return False, ""
        if t.reason:  # a room object that was moved stays in use
            return True, t.reason
        if scanning:
            return False, ""
        if t.category in self.cfg.reach_gated_categories and not self._in_reach(t, hands):
            return False, ""  # out of the candidate's reach
        return t.strong_hits >= self.cfg.min_track_hits, "appeared during session"

    def _near(self, t: ObjectTrack, hand: Tuple[float, float]) -> bool:
        x1, y1, x2, y2 = t.box
        dx = max(x1 - hand[0], 0.0, hand[0] - x2)
        dy = max(y1 - hand[1], 0.0, hand[1] - y2)
        return math.hypot(dx, dy) <= self.cfg.hand_proximity * t.diagonal

    def environment_summary(self) -> List[EnvironmentItem]:
        counts: Dict[str, int] = {}
        for tr in self._environment_log.values():
            if tr.hits >= 2:
                counts[tr.label] = counts.get(tr.label, 0) + 1
        items = [EnvironmentItem(label, n, "present at session start (static)") for label, n in sorted(counts.items())]
        for label, n in sorted(self._allowed_seen.items()):
            items.append(EnvironmentItem(label, n, "allowed by policy (noted only)"))
        return items
