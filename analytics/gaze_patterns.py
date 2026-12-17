"""Gaze and hand patterns that suggest outside help.

READING_PATTERN
    While reading, the gaze drifts slowly along a line and then jumps back to the start
    of the next one. Several such lines in a short window, all returning in the same
    direction, indicate reading. The alert says whether the text was on or off the screen.

OFFSCREEN_FIXATION
    The gaze keeps returning to the same off-screen spot, such as a second monitor or
    notes beside the camera, for a substantial total time.

LAP_ACTIVITY
    Repeatedly, a hand leaves through the bottom of the frame and the candidate looks
    down while it is hidden. Hands that are never in view do not trigger it.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from config import GazePatternConfig


@dataclass
class PatternSignals:
    active: Dict[str, str] = field(default_factory=dict)
    reading_lines: int = 0


class GazePatternAnalyzer:
    """Tracks gaze and hand history and reports the patterns described above."""

    def __init__(self, cfg: GazePatternConfig, pitch_down_deg: float = 22.0):
        self.cfg = cfg
        self.pitch_down_deg = pitch_down_deg
        # reading
        self._gaze: Deque[Tuple[float, float, bool]] = deque()  # (t, yaw, on_screen)
        self._lines: Deque[Tuple[float, int, bool]] = deque()  # (t, sweep sign, on_screen)
        self._sweep_refractory = -1e9
        # fixation
        self._off: Deque[Tuple[float, float, float, float, int]] = deque()  # t, dt, yaw, pitch, episode
        self._episode = 0
        self._was_off = False
        self._last_t: Optional[float] = None
        # lap
        self._hand_seen_t = -1e9
        self._hand_last_low = False
        self._hidden_since: Optional[float] = None
        self._down_time = 0.0
        self._episode_counted = False
        self._lap_events: Deque[float] = deque()
        self._eyes_down = False

    def update(
        self,
        t: float,
        face_present: bool,
        gaze_yaw: float,
        gaze_pitch: float,
        looking_at_screen: Optional[bool],
        eye_reliability: float,
        hand_points: Sequence[Tuple[float, float]],
        frame_height: float,
        eyes_down: bool = False,
    ) -> PatternSignals:
        sig = PatternSignals()
        self._eyes_down = eyes_down
        dt = 0.0 if self._last_t is None else min(0.5, max(0.0, t - self._last_t))
        self._last_t = t
        if face_present and looking_at_screen is not None:
            self._reading(t, gaze_yaw, bool(looking_at_screen), eye_reliability, sig)
            self._fixation(t, dt, gaze_yaw, gaze_pitch, not looking_at_screen, sig)
        else:
            self._was_off = False
        self._lap(t, dt, face_present, gaze_pitch, hand_points, frame_height, sig)
        return sig

    def _reading(self, t, yaw, on_screen, reliability, sig):
        cfg = self.cfg
        if reliability < cfg.reading_min_eye_reliability:
            self._gaze.clear()
            return
        self._gaze.append((t, yaw, on_screen))
        while self._gaze and t - self._gaze[0][0] > 4.0:
            self._gaze.popleft()

        if t >= self._sweep_refractory:
            # A fast jump within the last reading_max_sweep_seconds.
            for ts, ys, _ in self._gaze:
                if t - ts > cfg.reading_max_sweep_seconds:
                    continue
                jump = yaw - ys
                min_sweep = cfg.reading_min_sweep_eyes_down_deg if self._eyes_down else cfg.reading_min_sweep_deg
                if abs(jump) >= min_sweep:
                    if self._preceded_by_drift(ts, ys, -np.sign(jump), abs(jump)):
                        self._lines.append((t, int(np.sign(jump)), on_screen))
                    self._sweep_refractory = t + 0.3
                    break

        while self._lines and t - self._lines[0][0] > cfg.reading_window_seconds:
            self._lines.popleft()
        if self._lines:
            # Count only sweeps in the dominant direction; left-to-right text sweeps back leftwards.
            signs = [s for _, s, _ in self._lines]
            dominant = max(set(signs), key=signs.count)
            n = signs.count(dominant)
            sig.reading_lines = n
            if n >= cfg.reading_min_lines:
                where = sum(1 for _, s, on in self._lines if s == dominant and on)
                place = "on-screen" if where * 2 >= n else "off-screen"
                sig.active["READING_PATTERN"] = (
                    f"Line-by-line reading eye movements ({n} lines in " f"{cfg.reading_window_seconds:.0f}s, {place})"
                )

    def _preceded_by_drift(self, sweep_t, sweep_yaw, drift_sign, sweep_size) -> bool:
        """Check that the gaze drifted slowly the other way, about as far, before the sweep."""
        before = [(ts, ys) for ts, ys, _ in self._gaze if sweep_t - 3.0 <= ts <= sweep_t]
        if len(before) < 3:
            return False
        # The line starts at the most recent extreme point opposite to the drift direction;
        # an earlier one may belong to the previous line.
        extreme = min(drift_sign * y for _, y in before)
        start_t, start_y = [p for p in before if drift_sign * p[1] <= extreme + 0.5][-1]
        drift = drift_sign * (sweep_yaw - start_y)
        if drift < 0.5 * sweep_size or sweep_t - start_t < self.cfg.reading_min_drift_seconds:
            return False
        # The drift must be gradual; a single jump between two fixations is not reading.
        seg = [(ts, ys) for ts, ys in before if ts >= start_t]
        max_step = max(2.5 if self._eyes_down else 4.0, 0.4 * sweep_size)
        j = 0
        for ts, ys in seg:
            while seg[j][0] < ts - 0.2:
                j += 1
            if abs(ys - seg[j][1]) > max_step:
                return False
        return True

    def _fixation(self, t, dt, yaw, pitch, off_screen, sig):
        cfg = self.cfg
        if off_screen and not self._was_off:
            self._episode += 1
        self._was_off = off_screen
        while self._off and t - self._off[0][0] > cfg.fixation_window_seconds:
            self._off.popleft()
        if not off_screen:
            return
        self._off.append((t, dt, yaw, pitch, self._episode))
        if len(self._off) < 5:
            return
        arr = np.array(self._off)
        near = np.hypot(arr[:, 2] - yaw, arr[:, 3] - pitch) <= cfg.fixation_radius_deg
        total = float(arr[near, 1].sum())
        episodes = len(set(arr[near, 4].astype(int)))
        if total >= cfg.fixation_total_seconds and episodes >= cfg.fixation_min_episodes:
            horiz = "right" if yaw > 0 else "left"
            vert = "up" if pitch > 0 else "down"
            sig.active["OFFSCREEN_FIXATION"] = (
                f"Gaze keeps returning to the same off-screen spot (~{abs(yaw):.0f} deg {horiz}, "
                f"{abs(pitch):.0f} deg {vert}): {total:.0f}s over {episodes} looks"
            )

    def _lap(self, t, dt, face_present, pitch, hands, frame_h, sig):
        cfg = self.cfg
        if hands:
            low = max(y for _, y in hands) >= cfg.lap_bottom_fraction * frame_h
            self._hand_seen_t, self._hand_last_low = t, low
            self._hidden_since, self._down_time, self._episode_counted = None, 0.0, False
        elif self._hand_last_low and t - self._hand_seen_t <= 30.0:
            # The hand left through the bottom of the frame and is still out of view.
            if self._hidden_since is None:
                self._hidden_since = t
            if face_present and pitch <= -0.6 * self.pitch_down_deg:
                self._down_time += dt
            if self._down_time >= cfg.lap_min_seconds and not self._episode_counted:
                self._episode_counted = True
                self._lap_events.append(t)
        while self._lap_events and t - self._lap_events[0] > cfg.lap_window_seconds:
            self._lap_events.popleft()
        n = len(self._lap_events)
        if n >= cfg.lap_count_threshold:
            sig.active["LAP_ACTIVITY"] = (
                f"Hands repeatedly go below the desk while looking down "
                f"({n} times in {cfg.lap_window_seconds:.0f}s), possibly a phone or notes "
                f"in the lap"
            )


def edge_intruders(
    people: List,
    candidate_box: Optional[Tuple[float, float, float, float]],
    w: int,
    h: int,
    min_conf: float,
    margin_frac: float,
) -> List:
    """Return people other than the candidate who touch the frame border."""
    mx, my = margin_frac * w, margin_frac * h
    out = []
    for p in people:
        if candidate_box is not None and tuple(p.bbox_xyxy) == tuple(candidate_box):
            continue
        if p.confidence < min_conf:
            continue
        x1, y1, x2, y2 = p.bbox_xyxy
        if candidate_box is not None:
            cx1, cy1, cx2, cy2 = candidate_box
            ix = max(0.0, min(x2, cx2) - max(x1, cx1)) * max(0.0, min(y2, cy2) - max(y1, cy1))
            if ix > 0.6 * (x2 - x1) * (y2 - y1):
                continue  # part of the candidate, such as an arm or a duplicate box
        if x1 <= mx or x2 >= w - mx or y1 <= my:
            out.append(p)
    return out
