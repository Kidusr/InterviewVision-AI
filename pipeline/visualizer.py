"""Draws the live overlay: detections, gaze, posture, calibration progress and alerts.

Sizes scale with the frame resolution.
"""

from typing import List, Optional, Tuple

import cv2
import numpy as np

from analytics.behavior_engine import FrameAnalysis
from analytics.calibration import CalibratedObservation
from analytics.object_monitor import ObjectMonitor, ObjectSignals
from detectors.face_gaze_estimator import FaceGazeResult
from detectors.pose_estimator import PoseResult
from detectors.yolo_detector import YOLOResult

GREEN = (0, 220, 0)
ORANGE = (0, 165, 255)
RED = (0, 0, 255)
YELLOW = (0, 220, 255)
WHITE = (240, 240, 240)
GREY = (200, 200, 200)
PANEL = (42, 23, 15)


class Visualizer:
    """Renders the monitoring overlay onto a copy of the frame."""

    def __init__(self):
        self.font = cv2.FONT_HERSHEY_SIMPLEX

    def _text(self, img, text, org, scale, color, thick=1):
        cv2.putText(img, text, org, self.font, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
        cv2.putText(img, text, org, self.font, scale, color, thick, cv2.LINE_AA)

    def _panel(self, img, p1, p2, color, alpha):
        x1, y1 = max(0, p1[0]), max(0, p1[1])
        x2, y2 = min(img.shape[1], p2[0]), min(img.shape[0], p2[1])
        if x2 <= x1 or y2 <= y1:
            return
        roi = img[y1:y2, x1:x2]
        img[y1:y2, x1:x2] = cv2.addWeighted(roi, 1 - alpha, np.full_like(roi, color), alpha, 0)

    def draw_hud(
        self,
        frame: np.ndarray,
        yolo_res: YOLOResult,
        face_res: FaceGazeResult,
        pose_res: PoseResult,
        analysis: FrameAnalysis,
        fps: float = 30.0,
        calib: Optional[CalibratedObservation] = None,
        object_monitor: Optional[ObjectMonitor] = None,
        object_signals: Optional[ObjectSignals] = None,
        status_lines: Optional[List[Tuple[str, Tuple[int, int, int]]]] = None,
    ) -> np.ndarray:
        vis = frame.copy()
        h, w = vis.shape[:2]
        s = max(0.5, w / 1280.0)  # overlay scale
        lw = max(1, int(round(2 * s)))

        bar_h = int(62 * s)

        def label_y(y1: int) -> int:
            # Above the box, or just inside it when that would overlap the header bar.
            return y1 - int(8 * s) if y1 - int(8 * s) > bar_h + int(16 * s) else max(y1, bar_h) + int(20 * s)

        # 1. People and objects
        for person in yolo_res.people:
            x1, y1, x2, y2 = [int(v) for v in person.bbox_xyxy]
            is_cand = yolo_res.candidate_bbox is not None and tuple(person.bbox_xyxy) == tuple(yolo_res.candidate_bbox)
            color = GREEN if is_cand else ORANGE
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, lw)
            self._text(
                vis,
                f"{'Candidate' if is_cand else 'Person'} {person.confidence:.2f}",
                (x1 + 4, label_y(y1)),
                0.5 * s,
                color,
            )
        if object_monitor is not None:
            flagged = set(object_signals.flagged_track_ids) if object_signals else set()
            for tr in (tr for tr in object_monitor.tracks if tr.strong_hits > 0):
                x1, y1, x2, y2 = [int(v) for v in tr.box]
                if tr.track_id in flagged:
                    cv2.rectangle(vis, (x1, y1), (x2, y2), RED, lw + 1)
                    self._text(vis, tr.label.upper(), (x1, label_y(y1)), 0.6 * s, RED, 2)
                else:  # room baseline or allowed items
                    cv2.rectangle(vis, (x1, y1), (x2, y2), GREY, 1)
                    tag = "ENV" if tr.environment else "noted"
                    self._text(vis, f"{tr.label} ({tag})", (x1, label_y(y1)), 0.45 * s, GREY)
        else:
            for obj in (o for o in yolo_res.objects if not o.weak):
                x1, y1, x2, y2 = [int(v) for v in obj.bbox_xyxy]
                cv2.rectangle(vis, (x1, y1), (x2, y2), RED, lw + 1)
                self._text(vis, obj.class_name.upper(), (x1, label_y(y1)), 0.6 * s, RED, 2)

        # Hands at the ear or mouth
        if pose_res.hand_at_ear or pose_res.hand_at_mouth:
            for hx, hy in pose_res.hand_points:
                cv2.circle(vis, (int(hx), int(hy)), int(10 * s), ORANGE, lw)

        # 2. Face box and gaze arrow, relative to the screen direction
        if face_res.face_detected and face_res.face_bbox is not None:
            x1, y1, x2, y2 = [int(v) for v in face_res.face_bbox]
            judged = calib is not None and calib.is_looking_at_screen is not None
            ok = (not judged) or (calib.is_looking_at_screen and calib.is_facing_screen)
            color = GREY if not judged else (GREEN if ok else RED)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 1)
            if face_res.detection_mode == "far":
                self._text(vis, "FAR MODE (zoomed)", (x1, y2 + int(16 * s)), 0.45 * s, YELLOW)
            if judged and face_res.landmarks_2d is not None:
                nose = face_res.landmarks_2d[1]
                start = (int(nose[0]), int(nose[1]))
                length = max(40.0, (x2 - x1) * 0.9)
                dx = np.sin(np.radians(np.clip(calib.gaze_yaw_dev, -80, 80)))
                dy = -np.sin(np.radians(np.clip(calib.gaze_pitch_dev, -80, 80)))
                end = (int(start[0] + dx * length), int(start[1] + dy * length))
                cv2.arrowedLine(vis, start, end, color, lw, tipLength=0.25)

        # 3. Shoulder line
        if pose_res.pose_detected and pose_res.shoulders_visible and pose_res.landmarks_2d is not None:
            pts = pose_res.landmarks_2d
            ls = (int(pts[11][0]), int(pts[11][1]))
            rs = (int(pts[12][0]), int(pts[12][1]))
            cv2.line(vis, ls, rs, GREEN if pose_res.is_upright else ORANGE, lw)

        # 4. Header bar
        self._panel(vis, (0, 0), (w, bar_h), PANEL, 0.75)
        y1_txt, y2_txt = int(24 * s), int(50 * s)
        self._text(vis, f"FPS {fps:4.1f}", (int(12 * s), y1_txt), 0.55 * s, GREY)
        att = analysis.attention_score
        att_color = GREEN if att >= 75 else (YELLOW if att >= 50 else RED)
        self._text(vis, f"Attention {att:3.0f}%", (int(120 * s), y1_txt), 0.65 * s, att_color, 2)

        if calib is None or calib.is_looking_at_screen is None:
            focus_str, focus_color = "Focus: --", GREY
        elif calib.is_looking_at_screen and calib.is_facing_screen:
            focus_str, focus_color = "Focus: ON SCREEN", GREEN
        else:
            focus_str, focus_color = f"Focus: AWAY ({calib.gaze_direction})", RED
        self._text(vis, focus_str, (int(330 * s), y1_txt), 0.55 * s, focus_color)

        posture = calib.posture_status if calib else pose_res.posture_status
        self._text(vis, f"Posture: {posture}", (int(12 * s), y2_txt), 0.5 * s, GREY)
        if face_res.face_detected and face_res.distance_cm > 0:
            self._text(vis, f"Distance ~{face_res.distance_cm:.0f} cm", (int(250 * s), y2_txt), 0.5 * s, GREY)
        if calib is not None:
            status = {
                "CALIBRATED": "Calibrated",
                "CALIBRATING": "Calibrating",
                "WAITING_FOR_FACE": "Waiting for face",
            }.get(calib.status, calib.status)
            if calib.status == "CALIBRATED" and calib.model:
                status += f" ({calib.model})"
            if calib.status == "CALIBRATED" and calib.eye_reliability < 1.0:
                status += f" | eye trust {calib.eye_reliability * 100:.0f}%"
            self._text(vis, status, (int(470 * s), y2_txt), 0.5 * s, GREY)

        # 5. Calibration progress overlay
        if calib is not None and calib.status != "CALIBRATED":
            bw, bh = int(w * 0.6), int(80 * s)
            bx, by = (w - bw) // 2, int(h * 0.62)
            self._panel(vis, (bx, by), (bx + bw, by + bh), PANEL, 0.8)
            msg = calib.message or "Calibrating - look at your screen normally"
            self._text(vis, msg, (bx + int(14 * s), by + int(30 * s)), 0.6 * s, WHITE)
            px1, py1 = bx + int(14 * s), by + int(48 * s)
            px2, py2 = bx + bw - int(14 * s), by + int(64 * s)
            cv2.rectangle(vis, (px1, py1), (px2, py2), GREY, 1)
            fill = int(px1 + (px2 - px1) * max(0.0, min(1.0, calib.progress)))
            cv2.rectangle(vis, (px1, py1), (fill, py2), YELLOW, -1)
        elif calib is not None and calib.message:
            self._text(vis, calib.message, (int(12 * s), bar_h + int(26 * s)), 0.55 * s, YELLOW)

        # 6. Alert banner
        footer_y = h - int(10 * s)
        if analysis.active_alerts:
            lines, line = [], "ALERT: "
            max_chars = max(20, int(w / (11 * s)))
            for i, label in enumerate(analysis.active_alerts):
                piece = label if i == 0 else " | " + label
                if len(line) + len(piece) > max_chars and line != "ALERT: ":
                    lines.append(line)
                    line = "       " + label
                else:
                    line += piece
            lines.append(line)
            lh = int(28 * s)
            ah = lh * len(lines) + int(16 * s)
            self._panel(vis, (0, h - ah), (w, h), (0, 0, 180), 0.85)
            for k, text in enumerate(lines):
                self._text(
                    vis,
                    text,
                    (int(16 * s), h - ah + int(8 * s) + lh * (k + 1) - int(6 * s)),
                    0.6 * s,
                    (255, 255, 255),
                    2,
                )
            footer_y = h - ah - int(8 * s)
        self._text(vis, "c: recalibrate   q: quit", (w - int(250 * s), footer_y), 0.45 * s, GREY)
        # 7. Diagnostic lines below the header
        for k, (text, color) in enumerate(status_lines or []):
            self._text(vis, text, (w - int(330 * s), bar_h + int(24 * s) + k * int(22 * s)), 0.5 * s, color, 1)
        return vis
