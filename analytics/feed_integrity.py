"""Checks on the video signal itself.

Liveness
  FROZEN_FEED   The face region stops changing. A live camera always shows sensor noise
                and small movements.
  LOOPED_FEED   The face region repeats an earlier stretch of video at a constant time
                offset, as when a recording is played through a virtual camera.
  NO_BLINKING   No blink for a minute while the eyes are clearly visible. People blink
                10 to 20 times a minute.

Environment
  CAMERA_MOVED  Most of the background, with the candidate masked out, no longer matches
                the reference image. Correlation is used, so lighting and exposure
                changes do not trigger it.
  SCREEN_GLOW   The face brightens while the room does not, as when another screen is
                turned on in front of the candidate.
"""

import logging
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import FeedIntegrityConfig

logger = logging.getLogger(__name__)

Box = Tuple[float, float, float, float]


@dataclass
class FeedSignals:
    active: Dict[str, str] = field(default_factory=dict)
    camera_moved_event: bool = False  # true only on the frame the alert first fires


def _face_thumb(gray: np.ndarray, box: Box) -> Optional[np.ndarray]:
    h, w = gray.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None
    return cv2.resize(gray[y1:y2, x1:x2], (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)


class FeedIntegrityMonitor:
    """Runs the liveness and environment checks on each frame."""

    def __init__(self, cfg: FeedIntegrityConfig):
        self.cfg = cfg
        # frozen
        self._prev_face: Optional[np.ndarray] = None
        self._frozen_since: Optional[float] = None
        # loop
        self._history: Deque[Tuple[float, np.ndarray]] = deque()
        self._last_sample_t = -1e9
        self._loop_offset: Optional[float] = None
        self._loop_since: Optional[float] = None
        self._loop_last_match: float = -1e9
        # blinking
        self._last_blink_t: Optional[float] = None
        self._was_closed = False
        self._lid_hist: Deque[Tuple[float, float]] = deque()
        self._eyes_visible_since: Optional[float] = None
        # camera moved
        self._bg_ref: Optional[np.ndarray] = None
        self._bg_mask_ref: Optional[np.ndarray] = None
        self._moved_since: Optional[float] = None
        self._moved_latched = False
        # glow
        self._glow_ratio_base: Optional[float] = None
        self._glow_face_base = 1.0
        self._glow_room_base = 1.0
        self._glow_start: Optional[float] = None
        self._glow_samples: List[Tuple[float, float]] = []
        self._glow_since: Optional[float] = None

    def update(
        self,
        frame: np.ndarray,
        timestamp: float,
        face_box: Optional[Box],
        person_box: Optional[Box],
        eyes_closed: bool,
        eyes_reliable: bool,
        blocked: bool = False,
        blink_score: Optional[float] = None,
    ) -> FeedSignals:
        sig = FeedSignals()
        if blocked:
            return sig
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face = _face_thumb(gray, face_box) if face_box is not None else None

        self._check_frozen(face, timestamp, sig)
        self._check_loop(face, timestamp, sig)
        self._check_blinking(face is not None, eyes_closed, eyes_reliable, timestamp, sig, blink_score)
        self._check_camera_moved(gray, person_box or face_box, timestamp, sig)
        self._check_glow(gray, face_box, person_box, timestamp, sig)
        return sig

    def reset_reference(self):
        """Take a new background reference, for example after a deliberate camera move."""
        self._bg_ref = None
        self._moved_since = None
        self._moved_latched = False

    def _check_frozen(self, face, t, sig):
        if face is None:
            self._prev_face, self._frozen_since = None, None
            return
        if self._prev_face is not None:
            diff = float(np.mean(np.abs(face - self._prev_face)))
            if diff <= self.cfg.frozen_max_diff:
                if self._frozen_since is None:
                    self._frozen_since = t
                if t - self._frozen_since >= self.cfg.frozen_seconds:
                    sig.active["FROZEN_FEED"] = (
                        f"Video frozen: face pixel-identical for "
                        f"{t - self._frozen_since:.0f}s (still image or paused feed)"
                    )
            else:
                self._frozen_since = None
        self._prev_face = face

    def _check_loop(self, face, t, sig):
        cfg = self.cfg
        if face is None or t - self._last_sample_t < 1.0 / cfg.loop_sample_hz:
            if t - self._loop_last_match > 1.0:
                self._loop_offset, self._loop_since = None, None
            elif self._loop_since is not None and t - self._loop_since >= cfg.loop_seconds:
                sig.active["LOOPED_FEED"] = self._loop_text()
            return
        self._last_sample_t = t
        while self._history and t - self._history[0][0] > cfg.loop_history_seconds:
            self._history.popleft()

        past = [(ht, thumb) for ht, thumb in self._history if t - ht >= cfg.loop_min_offset_seconds]
        self._history.append((t, face))
        if len(past) < 8:
            return
        diffs = np.array([float(np.mean(np.abs(face - thumb))) for _, thumb in past])
        k = int(np.argmin(diffs))
        if self._loop_offset is not None:
            # Prefer the frame at the offset already being tracked if it matches about as well.
            times = np.array([ht for ht, _ in past])
            near = np.abs((t - times) - self._loop_offset) <= 0.5
            if near.any():
                kk = int(np.flatnonzero(near)[np.argmin(diffs[near])])
                if diffs[kk] <= max(cfg.loop_max_diff, 0.35 * float(np.median(diffs))):
                    k = kk
        best_t, best_d = past[k][0], float(diffs[k])
        # A repeat is nearly identical to an earlier frame, or much closer to it than to
        # typical earlier frames, since a re-encoded loop adds new compression noise each time.
        # The face must also be moving: when someone sits still, every frame resembles one
        # from a few seconds earlier.
        prev = self._history[-2][1]  # previous sample; the current one is [-1]
        motion = float(np.mean(np.abs(face - prev)))
        repeat = (
            (best_d <= cfg.loop_max_diff or best_d <= 0.35 * float(np.median(diffs)))
            and motion >= cfg.loop_min_motion
            and best_d <= 0.5 * motion
        )

        # A frozen image matches everything; that is reported as FROZEN_FEED instead.
        if repeat and "FROZEN_FEED" not in sig.active:
            offset = t - best_t
            if self._loop_offset is not None and abs(offset - self._loop_offset) <= 0.5:
                self._loop_last_match = t
                if t - self._loop_since >= cfg.loop_seconds:
                    sig.active["LOOPED_FEED"] = self._loop_text()
            else:
                self._loop_offset, self._loop_since, self._loop_last_match = offset, t, t
        elif t - self._loop_last_match > 1.0:
            self._loop_offset, self._loop_since = None, None

    def _loop_text(self) -> str:
        return f"Video appears to be a recording on a loop: frames repeat from " f"{self._loop_offset:.0f}s earlier"

    def _check_blinking(self, face_present, eyes_closed, eyes_reliable, t, sig, blink_score=None):
        if not face_present or not eyes_reliable:
            self._eyes_visible_since = None
            return
        if self._eyes_visible_since is None:
            self._eyes_visible_since = t
        if eyes_closed and not self._was_closed:
            self._last_blink_t = t
        self._was_closed = eyes_closed
        # At webcam frame rates most blinks fall between frames, so a sudden partial lid dip
        # relative to the recent median also counts as a blink.
        if blink_score is not None:
            self._lid_hist.append((t, blink_score))
            while self._lid_hist and t - self._lid_hist[0][0] > 5.0:
                self._lid_hist.popleft()
            if len(self._lid_hist) >= 5:
                typical = float(np.median([b for _, b in self._lid_hist]))
                if blink_score - typical >= self.cfg.blink_dip:
                    self._last_blink_t = t
        since = max(self._last_blink_t or -1e9, self._eyes_visible_since)
        if t - since >= self.cfg.no_blink_seconds:
            sig.active["NO_BLINKING"] = (
                f"No blink for {t - since:.0f}s while the eyes were visible " f"(possible photo or static image)"
            )

    def _background(self, gray, person_box) -> Tuple[np.ndarray, np.ndarray]:
        h, w = gray.shape[:2]
        small = cv2.resize(gray, (80, 45), interpolation=cv2.INTER_AREA).astype(np.float32)
        mask = np.ones_like(small, dtype=bool)
        if person_box is not None:
            sx, sy = 80.0 / w, 45.0 / h
            x1, y1, x2, y2 = person_box
            pw = (x2 - x1) * 0.35  # margin for arms, hair and leaning
            cx1, cx2 = max(0, int((x1 - pw) * sx)), min(80, int(math.ceil((x2 + pw) * sx)))
            mask[max(0, int((y1 - pw) * sy)) :, cx1:cx2] = False
        return small, mask

    def _check_camera_moved(self, gray, person_box, t, sig):
        """Detect a moved camera by correlating background tiles with the reference.

        A candidate moving their arms or leaning changes a few tiles near them; a moved
        camera changes nearly all of them.
        """
        cfg = self.cfg
        small, mask = self._background(gray, person_box)
        if self._bg_ref is None:
            self._bg_ref, self._bg_mask_ref = small, mask
            return
        valid, changed, unchanged_mask = 0, 0, np.zeros_like(mask)
        th, tw = 9, 10
        for y in range(0, 45, th):
            for x in range(0, 80, tw):
                m = mask[y : y + th, x : x + tw] & self._bg_mask_ref[y : y + th, x : x + tw]
                if m.mean() < 0.8:
                    continue  # partly covered by the candidate
                a = small[y : y + th, x : x + tw][m]
                b = self._bg_ref[y : y + th, x : x + tw][m]
                if min(float(a.std()), float(b.std())) < cfg.moved_min_texture:
                    continue  # too little texture to judge
                a, b = a - a.mean(), b - b.mean()
                corr = float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
                valid += 1
                if corr < cfg.moved_min_correlation:
                    changed += 1
                else:
                    unchanged_mask[y : y + th, x : x + tw] = m
        if valid < cfg.moved_min_tiles:
            self._moved_since = None
            return
        frac = changed / valid
        if frac >= cfg.moved_changed_fraction:
            if self._moved_since is None:
                self._moved_since = t
            if t - self._moved_since >= cfg.moved_seconds:
                sig.active["CAMERA_MOVED"] = (
                    f"Camera moved or repositioned: {frac * 100:.0f}% of the " f"background changed"
                )
                if not self._moved_latched:
                    sig.camera_moved_event = True
                    self._moved_latched = True
        else:
            self._moved_since = None
            self._moved_latched = False
            # Follow slow changes such as daylight in tiles that still match.
            self._bg_ref = np.where(unchanged_mask, 0.98 * self._bg_ref + 0.02 * small, self._bg_ref)

    def _check_glow(self, gray, face_box, person_box, t, sig):
        """Detect the face brightening while the walls beside and above the head do not."""
        cfg = self.cfg
        if face_box is None:
            self._glow_since = None
            return
        h, w = gray.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in face_box]
        fw = max(1, x2 - x1)
        face = gray[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
        room_mask = np.zeros((h, w), bool)
        top = max(0, y2)  # rows level with or above the face, so the torso is excluded
        room_mask[:top, : max(0, x1 - fw)] = True
        room_mask[:top, min(w, x2 + fw) :] = True
        if person_box is not None:
            px1, py1, px2, py2 = [int(v) for v in person_box]
            room_mask[max(0, py1) : max(0, py2), max(0, px1) : max(0, px2)] = False
        if face.size < 100 or room_mask.sum() < 0.02 * h * w:
            return
        face_b, room_b = float(face.mean()) + 1.0, float(gray[room_mask].mean()) + 1.0

        if self._glow_start is None:
            self._glow_start = t
        if t - self._glow_start < cfg.glow_warmup_seconds:
            self._glow_samples.append((face_b, room_b))  # auto-exposure may still be settling
            return
        if self._glow_ratio_base is None:
            arr = np.array(self._glow_samples[len(self._glow_samples) // 2 :] or [(face_b, room_b)])
            self._glow_face_base, self._glow_room_base = float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))
            self._glow_ratio_base = self._glow_face_base / self._glow_room_base

        face_rise = face_b / self._glow_face_base - 1.0
        room_change = abs(room_b / self._glow_room_base - 1.0)
        jump = (face_b / room_b) / self._glow_ratio_base - 1.0
        if jump >= cfg.glow_ratio_jump and face_rise >= cfg.glow_face_rise and room_change <= cfg.glow_room_max_change:
            if self._glow_since is None:
                self._glow_since = t
            if t - self._glow_since >= cfg.glow_seconds:
                sig.active["SCREEN_GLOW"] = (
                    f"Light on the face rose {face_rise * 100:.0f}% while the room "
                    f"did not (possible additional screen turned on)"
                )
        else:
            self._glow_since = None
            a = 0.01  # follow slow lighting changes
            self._glow_face_base += a * (face_b - self._glow_face_base)
            self._glow_room_base += a * (room_b - self._glow_room_base)
            self._glow_ratio_base = self._glow_face_base / self._glow_room_base


def list_camera_devices() -> List[str]:
    """Return the names of camera devices on this machine, or an empty list if unknown."""
    import glob
    import json
    import platform
    import subprocess

    names: List[str] = []
    try:
        system = platform.system()
        if system == "Darwin":
            out = subprocess.run(
                ["system_profiler", "SPCameraDataType", "-json"], capture_output=True, text=True, timeout=10
            ).stdout
            names = [d.get("_name", "") for d in json.loads(out or "{}").get("SPCameraDataType", [])]
        elif system == "Linux":
            for p in glob.glob("/sys/class/video4linux/*/name"):
                with open(p) as f:
                    names.append(f.read().strip())
        elif system == "Windows":
            out = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Get-PnpDevice -Class Camera,Image | Select-Object -ExpandProperty FriendlyName",
                ],
                capture_output=True,
                text=True,
                timeout=15,
            ).stdout
            names = [n.strip() for n in out.splitlines() if n.strip()]
    except Exception as e:
        logger.debug(f"Could not list camera devices: {e}")
    return [n for n in names if n]


def find_virtual_cameras(names: List[str], keywords: List[str]) -> List[str]:
    """Return the device names that match a virtual-camera keyword."""
    hits = []
    for n in names:
        low = n.lower()
        for k in keywords:
            # Match whole words, so that "camo" does not match "camera".
            if any(tok == k or tok.startswith(k + " ") for tok in [low] + low.split()) or f" {k} " in f" {low} ":
                hits.append(n)
                break
    return hits
