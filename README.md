# InterviewVision AI

Webcam-based integrity monitoring for remote interviews.

InterviewVision watches a live camera feed (or a recording) and flags behaviour that a human reviewer would want to look at: a phone in hand, a second person in the room, notes on the desk, repeated glances off-screen, a different person taking the seat, or a video feed that isn't live. At the end of a session it writes a JSON and an HTML report with a timeline of events and a risk score that shows how it was reached.

It is built for ordinary setups. The camera can be above the screen, beside it, or on a second monitor, and the candidate can sit close, lean back or move around. Gaze is judged against where the candidate's screen actually is, which the system learns in the first few seconds.

<!-- Add a short screen recording here, e.g. docs/demo.gif -->

## Quick start

Requires Python 3.9–3.12.

```bash
git clone https://github.com/Kidusr/InterviewVision-AI.git
cd InterviewVision-AI

python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python main.py
```

Look at your screen for the first three seconds while the system calibrates. Press `q` to end the session; the report is written to `reports/`.

Model weights (about 70 MB) are downloaded on the first run.

| Key | Action |
| --- | --- |
| `c` | Recalibrate, e.g. after moving the camera |
| `i` | Compare a photo ID held up to the camera with the enrolled candidate |
| `q` | End the session and write the report |

### Other ways to run it

```bash
python main.py --source interview.mp4      # analyse a recording
python main.py --source 1                  # use a different camera
python main.py --id-photo id_card.jpg      # verify the candidate against an ID photo
python main.py --record session.mp4        # save the raw video for later replay
python main.py --no-display                # headless
python main.py --demo                      # smoke test with synthetic frames
```

## What it detects

**Objects.** Phones, laptops, monitors, tablets, books, notebooks, loose paper, sticky notes, earbuds, smartwatches and calculators. Objects that are already in the room when the session starts, such as a bookshelf, are recorded but only raise an alert if they are picked up or handled. Headphones are allowed by default.

**People.** A second person in the frame, someone partly visible at the edge, the candidate leaving, or a different person taking the seat (face recognition, checked once a second).

**Behaviour.**

- looking away from the screen, or down below it, for several seconds
- glancing in the same direction repeatedly
- eyes lowered while the head stays still, as when reading a phone in the lap
- line-by-line reading eye movements
- gaze returning to the same off-screen spot (a second monitor or notes)
- a hand held at the ear or over the mouth
- talking while looking away
- hands repeatedly going below the desk

**Video feed.** A covered camera, a frozen or looped video, no blinking for a minute, virtual-camera software (OBS and similar), the camera being moved, and a second screen lighting up the candidate's face.

Every event in the report has a timestamp, a duration and a plain-language description. The risk score adds up points per event type, so a reviewer can see which events drove it.

## How it works

```mermaid
flowchart LR
    F[Camera frame] --> P[Pose]
    F --> Y[Object detection]
    P --> G[Face and gaze]
    Y --> G
    G --> C[Calibration]
    G --> I[Identity]
    F --> V[Feed checks]
    C --> E[Behaviour engine]
    Y --> O[Object tracking]
    O --> E
    I --> E
    V --> E
    E --> H[Live overlay]
    E --> R[Report]
```

Each frame goes through MediaPipe pose and face landmarking, YOLO object detection and a set of temporal analysers. Alerts are debounced: a condition has to hold for a short time before it opens (0.5 s for a phone, 3.5 s for looking away) and has to clear for 0.8 s before it closes, so a single noisy frame never becomes an incident.

### Camera placement

Head-pose and gaze models measure angles relative to the camera, but candidates look at their screen. With fixed thresholds, a camera mounted to the side flags an attentive candidate as looking away for the entire session.

During calibration the system intersects the candidate's gaze rays with the plane of the camera. Webcams sit in, or very close to, the plane of the screen, so the median intersection is a good estimate of where the screen is. After that, every frame is judged by how far the gaze deviates from the direction of that point as seen from the candidate's current head position. Leaning in, sitting back and sliding sideways are handled geometrically without recalibrating. When the geometry is degenerate (the camera almost perpendicular to the screen) it falls back to angle baselines.

MediaPipe's head rotation is only partly corrected for where the face sits in the image; a face near the edge of the frame read about 25° off. Measurements are therefore always taken on a crop centred on the head and rotated back into camera space, which makes the result independent of where the candidate sits.

### Distance

Faces further than about 1.5 m are too small for MediaPipe's face detector, so the head region is found from the body pose or person box, cropped and upscaled. Eye gaze is weighted down as the eyes get smaller and is ignored below about 18 px, where only head pose is used. Thresholds widen slightly at distance to account for landmark noise.

### Objects

Object detection runs three passes on a schedule: YOLO11s on the full frame, a zoomed pass on the candidate when they are far from the camera, and a YOLO-World model for items COCO doesn't cover (earbuds, notes, smartwatches). The YOLO-World vocabulary is baked into the model file, so no text encoder is needed at runtime. To add items:

```bash
python tools/build_object_vocabulary.py --add "pen"
```

### Identity

The candidate is enrolled from the first clear, frontal frames using OpenCV's YuNet detector and SFace embeddings. Each later check compares against that enrolment. The threshold adapts to the candidate's own similarity scores, and when a different person is confirmed the system recalibrates gaze for them instead of applying the original candidate's baseline.

## Results

Measured on an Apple M-series Mac at 1280×720.

| | |
| --- | --- |
| Throughput, all detectors enabled | ~15 FPS |
| Phone found in a single frame (59 close-up COCO photos) | 80% |
| False phone in a single frame (200 phone-free close-ups) | 1.5% |
| Face similarity, same person (test images) | 0.79–0.99 |
| Face similarity, different person | below 0.3 |
| Time to flag a person swap | 2–3 s |
| Memory over a 2.5-minute session | flat (~360 MB GPU) |

Most missed phones were held edge-on, largely covered by a hand, or below the frame. The behaviour signals (looking down, hand at ear, hands below the desk) are there to cover those cases.

## Configuration

All thresholds live in `config.py`, grouped by component and commented. The values most likely to need adjusting for a particular deployment are the object confidence thresholds (`YOLOConfig.label_thresholds`), the alert onset times (`ThresholdsConfig`) and which objects are allowed (`ObjectPolicyConfig.allowed_labels`).

The object detectors run on the GPU (Apple MPS or CUDA) when available. MediaPipe runs on the CPU: its GPU delegate on macOS leaks memory with every frame and exhausts the GPU within a few minutes.

## Project layout

```
main.py                      command-line entry point
config.py                    all settings
detectors/                   face/gaze, pose, object detection, identity
analytics/                   calibration, behaviour rules, object tracking,
                             feed checks, gaze patterns, reporting
pipeline/                    per-frame orchestration and the live overlay
tools/                       YOLO-World vocabulary builder
tests/                       unit and integration tests
```

## Tests

```bash
python -m unittest discover tests
```

There are 100 tests. Most use synthetic inputs with known ground truth (a camera placed 40 cm to the side, a candidate sliding across the frame, a looped clip), and each detector is tested both on what it should catch and on ordinary behaviour it should leave alone. A smaller set runs the real models on sample images and is skipped if the models aren't available.

Code is formatted with [black](https://github.com/psf/black) and checked with flake8:

```bash
black --check .
flake8
```

## Limitations

- There is no audio analysis, so whispering, a second voice or typing during answers are not detected.
- Liveness checks are passive. A frozen or looped feed is caught; a live deepfake is not.
- The virtual-camera check reports that such software is installed, not that it is the active camera.
- The eyes-down thresholds are relative to each candidate's own baseline but have not yet been tuned on a large set of recorded sessions.
- Calibration assumes the candidate looks at their screen for the first few seconds.

## License

This project is licensed under the [GNU Affero General Public License v3.0](LICENSE), the license of the Ultralytics YOLO library it is built on. `models/interview_objects_world.pt` is derived from Ultralytics YOLO-World and is covered by the same license. The MediaPipe and OpenCV models downloaded on first run are distributed by their authors under their own licenses.

## Responsible use

InterviewVision reports observable behaviour for a person to review. It does not decide whether someone cheated, and most of what it flags has innocent explanations: people look away to think, glance at their keyboard and pick up their phone to silence it. Candidates should be told they are being monitored, and any decision should be made by a person who has looked at the evidence.
