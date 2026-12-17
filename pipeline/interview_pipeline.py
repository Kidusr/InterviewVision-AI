"""Per-frame orchestration of the detectors and monitors.

Each frame goes through these steps:
  0. Covered-camera check
  1. Pose: posture, head region, hand positions
  2. Object detection: people, phones, screens, paper, earbuds and other items
  3. Face and gaze: head pose and eye gaze, using the head region to zoom in on small faces
  4. Calibration: head and gaze judged against the learned screen location
  5. Object monitor: room baseline versus new or handled objects
  6. Identity and feed integrity
  7. Gaze patterns and people at the frame edge
  8. Behaviour engine: debounced alerts, attention and risk score
  9. Overlay
"""

import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from analytics.behavior_engine import BehaviorEngine, FrameAnalysis, SessionMetrics
from analytics.calibration import AdaptiveCalibrator, CalibratedObservation
from analytics.feed_integrity import FeedIntegrityMonitor, find_virtual_cameras, list_camera_devices
from analytics.gaze_patterns import GazePatternAnalyzer, edge_intruders
from analytics.object_monitor import ObjectMonitor
from analytics.reporter import InterviewReporter
from config import SystemConfig, default_config
from detectors.face_gaze_estimator import FaceGazeEstimator, FaceGazeResult
from detectors.identity import FaceIdentityVerifier, IdCheckResult
from detectors.pose_estimator import PoseEstimator, PoseResult
from detectors.yolo_detector import YOLODetector, YOLOResult

from .visualizer import Visualizer

logger = logging.getLogger(__name__)

WINDOW_NAME = "InterviewVision AI"


class InterviewPipeline:
    """Runs every detector and monitor on each frame and writes the session report."""

    def __init__(self, config: Optional[SystemConfig] = None):
        self.config = config or default_config()
        cfg = self.config
        mock = cfg.mock_detectors

        logger.info("Loading models")
        self.yolo = YOLODetector(cfg.yolo, cfg.hardware, mock=mock)
        gpu = cfg.hardware.mediapipe_gpu and cfg.hardware.device != "cpu"
        self.face_gaze = FaceGazeEstimator(
            cfg.facemesh, cfg.thresholds, cfg.camera, mock=mock, auto_download=cfg.auto_download_models, use_gpu=gpu
        )
        self.pose = PoseEstimator(
            cfg.pose,
            cfg.thresholds,
            mock=mock,
            auto_download=cfg.auto_download_models,
            use_gpu=gpu,
            signals_cfg=cfg.signals,
        )
        self.calibrator = AdaptiveCalibrator(cfg.calibration, cfg.thresholds)
        self.object_monitor = ObjectMonitor(cfg.objects)
        self.behavior_engine = BehaviorEngine(cfg.analytics, cfg.thresholds, cfg.signals)
        self.feed_monitor = FeedIntegrityMonitor(cfg.feed)
        self.patterns = GazePatternAnalyzer(cfg.gaze_patterns, cfg.thresholds.gaze_pitch_down_deg)
        self.identity: Optional[FaceIdentityVerifier] = None
        if cfg.identity.enabled and not mock:
            try:
                self.identity = FaceIdentityVerifier(cfg.identity, cfg.auto_download_models)
            except Exception as e:  # monitoring continues without identity checks
                logger.warning(f"Identity verification unavailable: {e}")
        self._pending_id_image: Optional[np.ndarray] = None
        self._face_missing_since: Optional[float] = None
        self._was_mismatch = False
        self._errors_seen, self._error_shown_until = 0, -1.0
        self._last_face_box = None
        self.visualizer = Visualizer()
        self.reporter = InterviewReporter(cfg.report_output_dir)

        self.prev_time: Optional[float] = None
        self.fps = 0.0
        self._clock_origin = time.time()

    def close(self):
        self.face_gaze.close()
        self.pose.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def recalibrate(self, reason: str = "manual request"):
        """Learn the screen location again, for example after the camera was moved."""
        self.calibrator.request_recalibration(reason, self.prev_time or 0.0)
        self.face_gaze.reset_tracking()
        self.feed_monitor.reset_reference()

    def set_id_photo(self, image: np.ndarray):
        """Set an ID photo to compare with the candidate once they are enrolled."""
        self._pending_id_image = image

    def check_id_now(self, frame: np.ndarray) -> Optional[IdCheckResult]:
        """Compare an ID held up to the camera with the candidate, ignoring the live face."""
        if self.identity is None:
            return None
        res = self.identity.check_id_image(frame, exclude_box=self._last_face_box)
        self._log_id_result(res)
        return res

    def _log_id_result(self, res: IdCheckResult):
        if res.match is False:
            self.behavior_engine.record_instant("ID_PHOTO_MISMATCH", res.message, self.prev_time)
        elif res.match is None:
            logger.warning(res.message)

    def check_virtual_cameras(self) -> List[str]:
        """Record an event if virtual-camera software, which can inject a fake feed, is installed."""
        hits = find_virtual_cameras(list_camera_devices(), self.config.feed.virtual_camera_keywords)
        if hits:
            self.behavior_engine.record_instant(
                "VIRTUAL_CAMERA",
                f"Virtual camera software present: {', '.join(hits)} "
                f"(could be used to inject a pre-recorded or fake video feed)",
                self.prev_time,
            )
            logger.warning(f"Virtual camera devices found: {hits}")
        return hits

    def identity_summary(self) -> Dict[str, Any]:
        if self.identity is None:
            return {"enabled": False}
        st = self.identity.status
        sims = st.similarities
        return {
            "enabled": True,
            "enrolled": st.enrolled,
            "gallery_views": len(self.identity.gallery),
            "checks": st.checks,
            "mismatch_checks": st.mismatch_checks,
            "median_similarity": round(float(np.median(sims)), 3) if sims else None,
            "min_similarity": round(float(min(sims)), 3) if sims else None,
            "match_threshold": self.config.identity.match_threshold,
            "id_check": self.identity.id_check.message or None,
        }

    def process_frame(
        self, frame: np.ndarray, timestamp: Optional[float] = None, draw_annotations: bool = True
    ) -> Tuple[np.ndarray, FrameAnalysis, Dict[str, Any]]:
        """Process one BGR frame.

        `timestamp` is in seconds; for video files pass the media time so that durations are
        correct. Returns the annotated frame, the frame analysis and the raw detector results.
        """
        t = (time.time() - self._clock_origin) if timestamp is None else float(timestamp)
        if self.prev_time is not None:
            dt = t - self.prev_time
            if dt > 1e-3:
                inst = 1.0 / dt
                self.fps = inst if self.fps == 0.0 else 0.9 * self.fps + 0.1 * inst
        self.prev_time = t
        h, w = frame.shape[:2]

        # 0. Covered camera: a very dark or featureless frame
        camera_blocked = self.is_camera_blocked(frame)

        # 1. Pose runs first: it works at a distance and locates the head and hands.
        pose_res: PoseResult = self.pose.estimate(frame, t)
        head_hint = pose_res.head_region

        # 2. Object detection; each pass runs on its own frame schedule.
        hint_pt = (head_hint[0], head_hint[1]) if head_hint else None
        yolo_res: YOLOResult = self.yolo.detect(frame, candidate_hint=hint_pt)

        # 3. Face, head pose and gaze
        face_res: FaceGazeResult = self.face_gaze.estimate(
            frame, t, head_hint=head_hint, person_box=yolo_res.candidate_bbox
        )

        # 4. Calibration
        calib: CalibratedObservation = self.calibrator.update(face_res, pose_res, t)

        # 5. Object monitor
        face_box = face_res.face_bbox if face_res.face_detected else None
        if face_box is None and head_hint is not None:  # face turned away; use the pose head region
            cx, cy, side = head_hint
            face_box = (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
        yolo_res.objects = self.object_monitor.resolve_phone_overlaps(
            self.object_monitor.drop_face_false_phones(yolo_res.objects, face_box)
        )
        object_signals = self.object_monitor.update(
            yolo_res.objects, t, hands=pose_res.hand_points, candidate_box=yolo_res.candidate_bbox, frame_height=h
        )

        # 6. Identity, liveness and feed integrity
        extra: Dict[str, str] = {}
        if face_res.face_detected:
            self._last_face_box = face_res.face_bbox
        feed = self.feed_monitor.update(
            frame,
            t,
            face_res.face_bbox if face_res.face_detected else None,
            yolo_res.candidate_bbox,
            eyes_closed=face_res.eyes_closed,
            eyes_reliable=face_res.face_detected and calib.eye_reliability >= 0.7,
            blocked=camera_blocked,
            blink_score=face_res.blink_score if face_res.face_detected else None,
        )
        extra.update(feed.active)
        if feed.camera_moved_event:
            # Only alert. Recalibrating or rescanning the room automatically would let a false
            # trigger teach the system that a phone or notes are part of the room.
            logger.warning("Camera moved; press 'c' to recalibrate if this was intended")
            self.feed_monitor.reset_reference()
        if self.identity is not None:
            extra.update(self._update_identity(frame, face_res, yolo_res, calib, t))

        # 7. Gaze patterns and people at the frame edge
        patterns = self.patterns.update(
            t,
            calib.face_present,
            calib.gaze_yaw_dev,
            calib.gaze_pitch_dev,
            calib.is_looking_at_screen,
            calib.eye_reliability,
            pose_res.hand_points,
            h,
            eyes_down=calib.eyes_down,
        )
        extra.update(patterns.active)
        if yolo_res.total_people_count <= 1 and not camera_blocked:
            edge = edge_intruders(
                yolo_res.people,
                yolo_res.candidate_bbox,
                w,
                h,
                self.config.yolo.edge_person_min_confidence,
                self.config.yolo.edge_margin_fraction,
            )
            if edge:
                side = "left" if edge[0].bbox_xyxy[0] < w / 2 else "right"
                extra["PERSON_AT_EDGE"] = f"Someone partially in view at the {side} edge of the frame"

        # 8. Behaviour engine
        analysis: FrameAnalysis = self.behavior_engine.process_frame(
            yolo_res=yolo_res,
            face_res=face_res,
            pose_res=pose_res,
            timestamp=t,
            calib=calib,
            object_signals=object_signals,
            camera_blocked=camera_blocked,
            extra_signals=extra,
        )

        # 9. Overlay
        annotated = frame
        if draw_annotations:
            annotated = self.visualizer.draw_hud(
                frame,
                yolo_res,
                face_res,
                pose_res,
                analysis,
                fps=self.fps,
                calib=calib,
                object_monitor=self.object_monitor,
                object_signals=object_signals,
                status_lines=self._status_lines(calib, t),
            )

        raw = {
            "yolo": yolo_res,
            "face_gaze": face_res,
            "pose": pose_res,
            "calibration": calib,
            "objects": object_signals,
            "camera_blocked": camera_blocked,
            "integrity": extra,
            "reading_lines": patterns.reading_lines,
            "identity": self.identity.status if self.identity else None,
            "fps": self.fps,
            "frame_size": (w, h),
        }
        return annotated, analysis, raw

    def _status_lines(self, calib: CalibratedObservation, t: float):
        """Return diagnostic lines for the overlay: identity, eye measurements, detector errors."""
        GREEN, RED, GREY = (0, 200, 0), (0, 0, 255), (200, 200, 200)
        lines = []
        if self.identity is not None:
            st = self.identity.status
            if not st.enrolled:
                lines.append(("ID: enrolling...", GREY))
            elif st.mismatch:
                lines.append((f"ID: DIFFERENT PERSON ({st.rolling_similarity:.2f})", RED))
            elif st.last_similarity is not None:
                lines.append((f"ID: verified ({st.last_similarity:.2f})", GREEN))
        if calib.eye_metrics is not None:
            look, lid, opening = calib.eye_metrics
            state, color = ("DOWN", RED) if calib.eyes_down else ("ok", GREY)
            lines.append((f"Eyes {state}: look {look:+.2f} lid {lid:+.2f} open {opening * 100:.0f}%", color))
        errs = self.yolo.error_count
        if errs > self._errors_seen:
            self._errors_seen, self._error_shown_until = errs, t + 3.0
        if t <= self._error_shown_until:
            lines.append((f"OBJECT DETECTION FAILING ({errs} errors)", RED))
        return lines

    def _update_identity(self, frame, face_res, yolo_res, calib, t) -> Dict[str, str]:
        ident = self.identity
        if not face_res.face_detected:
            if self._face_missing_since is None:
                self._face_missing_since = t
            elif t - self._face_missing_since > 3.0:
                ident.reset_recent()  # judge whoever returns on new evidence
            st = ident.status  # a brief dropout does not end a mismatch
        else:
            self._face_missing_since = None
            st = self._identity_check(ident, frame, face_res, yolo_res, calib, t)
        if st.mismatch != self._was_mismatch:
            # Judge whoever is in the seat against their own eye and posture baseline.
            self._was_mismatch = st.mismatch
            self.calibrator.request_recalibration(
                "auto: different person in the seat" if st.mismatch else "auto: candidate returned", t, automatic=True
            )
        if st.mismatch:
            return {
                "IDENTITY_MISMATCH": (
                    f"A different person appears to be in the seat (face similarity "
                    f"{st.rolling_similarity:.2f} to the enrolled candidate)"
                )
            }
        return {}

    def _identity_check(self, ident, frame, face_res, yolo_res, calib, t):
        st = ident.update(
            frame,
            face_res.face_bbox,
            t,
            frontal=calib.is_facing_screen is not False,
            single_face=face_res.num_faces <= 1 and yolo_res.total_people_count <= 1,
        )
        if self._pending_id_image is not None and st.enrolled:
            self._log_id_result(ident.check_id_image(self._pending_id_image))
            self._pending_id_image = None
        return st

    @staticmethod
    def _retime_recording(path: str, fps: float):
        """Rewrite the recording at the measured capture rate so that replay timing is correct."""
        tmp = path + ".tmp.mp4"
        src = cv2.VideoCapture(path)
        ok, frame = src.read()
        if not ok:
            return
        out = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame.shape[1], frame.shape[0]))
        while ok:
            out.write(frame)
            ok, frame = src.read()
        src.release()
        out.release()
        os.replace(tmp, path)
        logger.info(f"Recording saved: {path} ({fps:.1f} fps)")

    def is_camera_blocked(self, frame: np.ndarray) -> bool:
        """Return True for a very dark or near-uniform frame."""
        small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        sc = self.config.signals
        return float(gray.mean()) < sc.blocked_max_brightness or float(gray.std()) < sc.blocked_max_contrast

    def finish_session(
        self, candidate_id: str = "CANDIDATE-001", session_id: str = "SESSION-001"
    ) -> Tuple[SessionMetrics, str, str]:
        """Write the reports. Returns the metrics and the JSON and HTML report paths."""
        metrics = self.behavior_engine.compile_session_metrics(
            self.calibrator.summary(),
            self.object_monitor.environment_summary(),
            self.identity_summary(),
            {
                "detector_error_frames": self.yolo.error_count,
                "last_error": self.yolo.last_error or None,
                "mediapipe_gpu": bool(self.config.hardware.mediapipe_gpu),
            },
        )
        json_path = self.reporter.generate_json_report(metrics, candidate_id, session_id)
        html_path = self.reporter.generate_html_report(metrics, candidate_id, session_id)
        logger.info(f"JSON report: {json_path}")
        logger.info(f"HTML report: {html_path}")
        return metrics, json_path, html_path

    def _open_capture(self, source: Any) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            hint = ""
            if isinstance(source, int):
                hint = (
                    " - check that no other app is using the camera and that your terminal/IDE has "
                    "camera access (macOS: System Settings > Privacy & Security > Camera)."
                )
            raise RuntimeError(f"Unable to open video source: {source}{hint}")
        if isinstance(source, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.camera.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.camera.height)
        return cap

    def run_stream(
        self,
        source: Any = 0,
        display: bool = True,
        max_frames: Optional[int] = None,
        candidate_id: str = "CANDIDATE-001",
        session_id: str = "SESSION-001",
        record_path: Optional[str] = None,
    ) -> SessionMetrics:
        """Run on a camera or video file until it ends or the user quits, then write the reports.

        Keys: q or Esc to quit, c to recalibrate, i to check an ID held up to the camera.
        """
        cap = self._open_capture(source)
        is_live = isinstance(source, int)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        logger.info(
            f"Reading source {source} at {w}x{h}. " f"Keys: q quit, c recalibrate, i check an ID held up to the camera"
        )
        if is_live:
            self.check_virtual_cameras()

        frame_idx = 0
        file_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        writer = None
        record_start = time.time()
        if record_path:
            # Raw frames without the overlay, so the session can be replayed with --source.
            writer = cv2.VideoWriter(
                record_path, cv2.VideoWriter_fourcc(*"mp4v"), file_fps if not is_live else 15.0, (w, h)
            )
            logger.info(f"Recording raw video to {record_path}")
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    if is_live:
                        logger.error("Camera stopped delivering frames.")
                    break

                if is_live:
                    ts = None
                else:
                    pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                    ts = pos_ms / 1000.0 if pos_ms > 0 else frame_idx / file_fps

                annotated, _, _ = self.process_frame(frame, timestamp=ts, draw_annotations=display)
                frame_idx += 1
                if writer is not None:
                    writer.write(frame)

                if display:
                    cv2.imshow(WINDOW_NAME, annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        break
                    if key == ord("c"):
                        self.recalibrate("manual request (key 'c')")
                    if key == ord("i"):
                        res = self.check_id_now(frame)
                        if res is not None:
                            logger.info(res.message)

                if max_frames and frame_idx >= max_frames:
                    break
        except KeyboardInterrupt:
            logger.info("Interrupted; writing the report")
        finally:
            cap.release()
            if writer is not None:
                writer.release()
                if is_live and frame_idx:  # the live capture rate varies
                    self._retime_recording(record_path, frame_idx / max(1e-3, time.time() - record_start))
            if display:
                cv2.destroyAllWindows()

        metrics, _, _ = self.finish_session(candidate_id, session_id)
        return metrics
