"""Object and person detection in three passes, each on its own frame schedule.

  1. YOLO11s (COCO) on the full frame: people, phones, laptops, monitors and books.
  2. The same model on an upscaled crop around the candidate, where phones and notes are
     small in a webcam frame.
  3. A YOLO-World model with the interview vocabulary embedded, for objects COCO does not
     cover: earbuds, headphones, smartwatches, tablets, notes and calculators.

Each pass's results are kept until it next runs. Labels are normalised (for example "tv"
becomes "monitor") and duplicates across passes are merged.
"""

import logging
import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    import torch
    from ultralytics import YOLO

    ULTRALYTICS_AVAILABLE = True
except ImportError:  # pragma: no cover
    ULTRALYTICS_AVAILABLE = False

from config import HardwareConfig, YOLOConfig

logger = logging.getLogger(__name__)

Box = Tuple[float, float, float, float]

LABEL_ALIASES = {"tv": "monitor", "computer monitor": "monitor", "smartphone": "cell phone"}


@dataclass
class DetectionItem:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: Box  # (x1, y1, x2, y2)
    source: str = "coco"  # "coco", "zoom", "vocab" or "mock"
    weak: bool = False  # below the label's alert threshold; used only for the room baseline

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox_xyxy
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    @property
    def diagonal(self) -> float:
        x1, y1, x2, y2 = self.bbox_xyxy
        return float(np.hypot(x2 - x1, y2 - y1))

    def contains(self, x: float, y: float) -> bool:
        x1, y1, x2, y2 = self.bbox_xyxy
        return x1 <= x <= x2 and y1 <= y <= y2


@dataclass
class YOLOResult:
    people: List[DetectionItem] = field(default_factory=list)
    objects: List[DetectionItem] = field(default_factory=list)  # all detections other than people
    total_people_count: int = 0  # the candidate plus credible additional people
    candidate_bbox: Optional[Box] = None

    @property
    def phones(self) -> List[DetectionItem]:
        return [o for o in self.objects if o.class_name == "cell phone" and not o.weak]

    @property
    def phone_detected(self) -> bool:
        return bool(self.phones)


def box_iou(a: Box, b: Box) -> float:
    """Return the intersection over union of two boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def normalise_label(name: str) -> str:
    """Map model-specific label names to the names used in the configuration."""
    return LABEL_ALIASES.get(name, name)


def _inside_fraction(inner: Box, outer: Box) -> float:
    """Return the fraction of `inner`'s area that lies inside `outer`."""
    ix = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return ix * iy / area


def merge_detections(items: List[DetectionItem], iou: float = 0.45) -> List[DetectionItem]:
    """Keep the most confident of overlapping detections with the same label."""
    kept: List[DetectionItem] = []
    for it in sorted(items, key=lambda d: -d.confidence):
        if not any(k.class_name == it.class_name and box_iou(k.bbox_xyxy, it.bbox_xyxy) > iou for k in kept):
            kept.append(it)
    return kept


class YOLODetector:
    """Runs the detection passes and identifies the candidate among the people found."""

    def __init__(self, yolo_cfg: YOLOConfig, hw_cfg: HardwareConfig, mock: bool = False):
        self.cfg = yolo_cfg
        self.hw_cfg = hw_cfg
        self.mock = mock
        self.model = None
        self.vocab_model = None
        self.device = "cpu"
        self.half = False
        self._frame = 0
        self.error_count = 0  # frames on which a detection pass failed
        self.last_error = ""
        self._people: List[DetectionItem] = []
        self._coco_objects: List[DetectionItem] = []
        self._zoom_objects: List[DetectionItem] = []
        self._vocab_objects: List[DetectionItem] = []
        # The COCO passes run at the lowest weak threshold so that weak detections are returned.
        self._coco_floor = min(
            [yolo_cfg.confidence_threshold]
            + [yolo_cfg.weak_detection_fraction * v for v in yolo_cfg.label_thresholds.values()]
        )

        if mock:
            logger.warning("Object detector running in mock mode")
            return
        if not ULTRALYTICS_AVAILABLE:
            raise RuntimeError("ultralytics is not installed. Run: pip install -r requirements.txt")

        self.device = self._resolve_device(hw_cfg.device)
        logger.info(f"Loading {os.path.basename(self.cfg.model_name)} on {self.device}")
        self.model = self._load(self.cfg.model_name)
        self.half = bool(hw_cfg.enable_half_precision and self.device.startswith("cuda"))

        if self.cfg.open_vocab_enabled:
            if os.path.exists(self.cfg.open_vocab_model):
                try:
                    self.vocab_model = self._load(self.cfg.open_vocab_model)
                    vocab = [n for n in self.vocab_model.names.values() if n != "person"]
                    logger.info(f"Open-vocabulary detector loaded: {', '.join(vocab)}")
                except Exception as e:
                    logger.warning(f"Open-vocabulary detector unavailable, continuing without it: {e}")
            else:
                logger.warning(
                    f"Open-vocabulary model not found at {self.cfg.open_vocab_model}; "
                    f"build it with tools/build_object_vocabulary.py"
                )

    def _load(self, path: str):
        model = YOLO(path)
        if self.device != "cpu":
            try:
                model.to(self.device)
            except Exception as e:
                logger.warning(f"Could not move {os.path.basename(path)} to {self.device}, using CPU: {e}")
                self.device = "cpu"
                model.to("cpu")
        return model

    @staticmethod
    def _resolve_device(req_device: str) -> str:
        if req_device != "auto":
            return req_device
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def _predict(self, model, image, conf, classes=None):
        kwargs = {"half": True} if self.half else {}  # passing half=False is deprecated
        if classes is not None:
            kwargs["classes"] = classes
        return model.predict(
            source=image, conf=conf, iou=self.cfg.iou_threshold, verbose=False, device=self.device, **kwargs
        )

    def _collect(
        self, preds, model, source: str, offset=(0.0, 0.0), scale: float = 1.0, skip_people: bool = False
    ) -> Tuple[List[DetectionItem], List[DetectionItem]]:
        people, objects = [], []
        if not preds or preds[0].boxes is None:
            return people, objects
        boxes = preds[0].boxes
        for c, p, b in zip(boxes.cls.cpu().numpy().astype(int), boxes.conf.cpu().numpy(), boxes.xyxy.cpu().numpy()):
            name = normalise_label(model.names[int(c)])
            box = tuple(
                float(v)
                for v in (
                    b[0] / scale + offset[0],
                    b[1] / scale + offset[1],
                    b[2] / scale + offset[0],
                    b[3] / scale + offset[1],
                )
            )
            if name == "person":
                if not skip_people and float(p) >= self.cfg.confidence_threshold:
                    people.append(DetectionItem(int(c), "person", float(p), box, source))
                continue
            thr = self.cfg.label_thresholds.get(name, 0.5)
            if float(p) >= thr:
                objects.append(DetectionItem(int(c), name, float(p), box, source))
            elif float(p) >= self.cfg.weak_detection_fraction * thr:
                objects.append(DetectionItem(int(c), name, float(p), box, source, weak=True))
        return people, objects

    def _zoom_region(self, box: Box, w: int, h: int) -> Optional[Tuple[int, int, int, int]]:
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        # Widen the person box for hands and desk at the sides and extend it slightly below.
        rx1, rx2 = int(max(0, x1 - 0.25 * bw)), int(min(w, x2 + 0.25 * bw))
        ry1, ry2 = int(max(0, y1 - 0.05 * bh)), int(min(h, y2 + 0.10 * bh))
        if rx2 - rx1 < 32 or ry2 - ry1 < 32:
            return None
        return rx1, ry1, rx2, ry2

    def detect(self, frame: np.ndarray, candidate_hint: Optional[Tuple[float, float]] = None) -> YOLOResult:
        """Run the passes scheduled for this frame and return the combined results.

        `candidate_hint` is a pixel known to lie on the candidate, such as the head position
        from pose estimation, used to pick the candidate among several people.
        """
        h, w = frame.shape[:2]
        i = self._frame
        self._frame += 1

        if self.mock:
            people = []
            if frame.size > 0 and float(np.mean(frame)) > 5.0:
                people.append(
                    DetectionItem(
                        self.cfg.person_class_id, "person", 0.92, (w * 0.2, h * 0.15, w * 0.8, h * 0.95), "mock"
                    )
                )
            return self.summarize(people, [], w, h, candidate_hint)

        try:
            # 1. Full-frame COCO pass
            if i % max(1, self.cfg.run_every_n_frames) == 0:
                preds = self._predict(self.model, frame, self._coco_floor, self.cfg.target_classes)
                self._people, self._coco_objects = self._collect(preds, self.model, "coco")

            # 2. Zoom pass around the candidate
            cand = self.summarize(self._people, [], w, h, candidate_hint).candidate_bbox
            if (
                self.cfg.candidate_zoom_enabled
                and cand is not None
                and i % max(1, self.cfg.candidate_zoom_every_n_frames) == 1
            ):
                region = self._zoom_region(cand, w, h)
                self._zoom_objects = []
                if region is not None:
                    x1, y1, x2, y2 = region
                    scale = self.cfg.candidate_zoom_size_px / float(max(x2 - x1, y2 - y1))
                    # Only worthwhile when objects end up clearly larger than in the full-frame pass.
                    full_scale = self.cfg.candidate_zoom_size_px / float(max(w, h))
                    if scale / full_scale > 1.3:
                        crop = cv2.resize(frame[y1:y2, x1:x2], None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
                        classes = [c for c in self.cfg.target_classes if c != self.cfg.person_class_id]
                        preds = self._predict(self.model, crop, self._coco_floor, classes)
                        _, self._zoom_objects = self._collect(
                            preds, self.model, "zoom", (x1, y1), scale, skip_people=True
                        )

            # 3. Open-vocabulary pass
            if self.vocab_model is not None and i % max(1, self.cfg.open_vocab_every_n_frames) == 3:
                preds = self._predict(self.vocab_model, frame, self.cfg.open_vocab_floor)
                _, self._vocab_objects = self._collect(preds, self.vocab_model, "vocab", skip_people=True)
        except Exception as e:
            # Count failures so the overlay and report can show them; log only some of them.
            self.error_count += 1
            self.last_error = str(e).split("\n")[0][:160]
            if self.error_count <= 3 or self.error_count % 100 == 0:
                logger.error(f"Object detection error #{self.error_count}: {self.last_error}")
            if "out of memory" in self.last_error.lower() and self.device == "mps":
                torch.mps.empty_cache()

        objects = merge_detections(self._coco_objects + self._zoom_objects + self._vocab_objects)
        return self.summarize(self._people, objects, w, h, candidate_hint)

    def summarize(
        self,
        people: List[DetectionItem],
        objects: List[DetectionItem],
        w: int,
        h: int,
        candidate_hint: Optional[Tuple[float, float]] = None,
    ) -> YOLOResult:
        """Pick the candidate and count credible additional people."""
        result = YOLOResult(people=list(people), objects=list(objects))
        if not people:
            return result

        # The candidate is the largest person containing the hint point, or else the largest.
        pool = [p for p in people if candidate_hint and p.contains(*candidate_hint)] or people
        candidate = max(pool, key=lambda p: p.area)
        result.candidate_bbox = candidate.bbox_xyxy

        # Additional people must be confident and large enough, and not shown on a screen in
        # view, such as a video call preview.
        min_area = self.cfg.extra_person_min_area_ratio * w * h
        screens = [o.bbox_xyxy for o in objects if o.class_name in ("laptop", "monitor", "tablet") and not o.weak]
        extras = [
            p
            for p in people
            if p is not candidate
            and p.confidence >= self.cfg.extra_person_min_confidence
            and p.area >= min_area
            and not any(_inside_fraction(p.bbox_xyxy, s) >= 0.7 for s in screens)
        ]
        result.total_people_count = 1 + len(extras)
        return result
