"""Command-line entry point: monitor a live camera, analyse a recording, or run a demo.

Examples:
    python main.py                         # default camera
    python main.py --source 1              # another camera
    python main.py --source interview.mp4  # a recording
    python main.py --demo                  # synthetic frames, no camera or models needed
    python main.py --id-photo id_card.jpg  # also compare the candidate with an ID photo
"""

import argparse
import logging
import sys

import cv2
import numpy as np

from config import default_config
from pipeline.interview_pipeline import InterviewPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("InterviewVision")


def run_synthetic_demo(pipeline: InterviewPipeline, num_frames: int = 150):
    """Run a short session on synthetic frames with mock detectors."""
    logger.info(f"Running demo session ({num_frames} frames)")
    h, w = 480, 640
    fps = 30.0
    rng = np.random.default_rng(0)
    for i in range(num_frames):
        # Add motion and sensor noise; identical frames would be reported as a frozen feed.
        dx, dy = int(4 * np.sin(i / 11.0)), int(2 * np.sin(i / 7.0))
        frame = np.full((h, w, 3), 40, dtype=np.uint8)
        cv2.circle(frame, (w // 2 + dx, h // 2 + dy), 90, (180, 160, 140), -1)
        cv2.ellipse(frame, (w // 2 + dx, h + 20), (160, 200), 0, 0, 360, (70, 70, 70), -1)
        frame = np.clip(frame + rng.normal(0, 3, frame.shape), 0, 255).astype(np.uint8)
        _, analysis, _ = pipeline.process_frame(frame, timestamp=i / fps, draw_annotations=False)
        if i % 30 == 0:
            logger.info(
                f"Frame {i:03d}/{num_frames}: Attention={analysis.attention_score:.1f}%, "
                f"People={analysis.people_count}, Calibrating={analysis.calibrating}, "
                f"Alerts={analysis.active_alerts}"
            )

    metrics, json_path, html_path = pipeline.finish_session(
        candidate_id="DEMO-CANDIDATE", session_id="DEMO-SESSION-001"
    )
    print()
    print(f"Duration:         {metrics.total_duration_seconds:.2f} s")
    print(f"Frames:           {metrics.total_frames_processed}")
    print(f"Attention score:  {metrics.average_attention_score:.1f}%")
    print(f"Screen focus:     {metrics.screen_focus_percentage:.1f}%")
    print(f"Risk level:       {metrics.integrity_risk_level}")
    print(f"JSON report:      {json_path}")
    print(f"HTML report:      {html_path}")


def main():
    parser = argparse.ArgumentParser(description="Webcam-based integrity monitoring for remote interviews.")
    parser.add_argument("--source", type=str, default="0", help="camera index or video file path")
    parser.add_argument(
        "--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"], help="device for object detection"
    )
    parser.add_argument("--width", type=int, default=1280, help="requested capture width")
    parser.add_argument("--height", type=int, default=720, help="requested capture height")
    parser.add_argument("--demo", action="store_true", help="run on synthetic frames without a camera")
    parser.add_argument("--candidate-id", type=str, default="CANDIDATE-001", help="candidate identifier for the report")
    parser.add_argument("--session-id", type=str, default="SESSION-001", help="session identifier for the report")
    parser.add_argument("--no-display", action="store_true", help="run without the preview window")
    parser.add_argument("--max-frames", type=int, default=None, help="stop after this many frames")
    parser.add_argument(
        "--id-photo", type=str, default=None, help="photo ID image to compare with the candidate once enrolled"
    )
    parser.add_argument("--no-identity", action="store_true", help="disable face identity checks")
    parser.add_argument("--record", type=str, default=None, help="also save the raw video to this .mp4 file")
    args = parser.parse_args()

    config = default_config()
    config.hardware.device = args.device
    config.camera.width = args.width
    config.camera.height = args.height
    if args.demo:
        config.mock_detectors = True
    if args.no_identity:
        config.identity.enabled = False

    try:
        with InterviewPipeline(config) as pipeline:
            if args.id_photo:
                id_img = cv2.imread(args.id_photo)
                if id_img is None:
                    raise RuntimeError(f"Cannot read ID photo: {args.id_photo}")
                pipeline.set_id_photo(id_img)
            if args.demo:
                run_synthetic_demo(pipeline)
            else:
                source = int(args.source) if args.source.isdigit() else args.source
                pipeline.run_stream(
                    source=source,
                    display=not args.no_display,
                    max_frames=args.max_frames,
                    candidate_id=args.candidate_id,
                    session_id=args.session_id,
                    record_path=args.record,
                )
    except KeyboardInterrupt:
        logger.info("Interrupted")
    except Exception:
        logger.exception("Session failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
