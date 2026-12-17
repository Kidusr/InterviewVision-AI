"""Candidate swap detection and ID photo matching.

Faces are found with OpenCV's YuNet detector, which also gives the landmarks used for
alignment, and compared with SFace embeddings by cosine similarity.

* Enrolment: the first few clear frontal views of the candidate form a gallery.
* Verification: about once a second the current face is compared with the gallery. A
  rolling median below the mismatch cut-off means a different person is in the seat.
  Only confident matches are added to the gallery, so another person cannot gradually
  be absorbed into it.
* ID photo: the face on a photo ID, from an image file or held up to the camera, is
  compared with the enrolled candidate.
"""

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

from config import IdentityConfig
from .runtime import ensure_model

logger = logging.getLogger(__name__)

Box = Tuple[float, float, float, float]

DETECTOR_SCORE_THRESHOLD = 0.6
DETECTOR_NMS_THRESHOLD = 0.3
DETECTOR_TOP_K = 5000
# Similarity above the match threshold required before a view is added to the gallery.
GALLERY_ADD_MARGIN = 0.15


@dataclass
class IdentityStatus:
    enrolled: bool = False
    last_similarity: Optional[float] = None
    rolling_similarity: Optional[float] = None
    mismatch: bool = False
    checks: int = 0
    mismatch_checks: int = 0
    similarities: List[float] = field(default_factory=list)


@dataclass
class IdCheckResult:
    performed: bool = False
    similarity: Optional[float] = None
    match: Optional[bool] = None
    message: str = ""


class FaceIdentityVerifier:
    """Enrols the candidate's face and checks that the same person stays in the seat."""

    def __init__(self, cfg: IdentityConfig, auto_download: bool = True):
        self.cfg = cfg
        det_path = ensure_model(cfg.detector_path, cfg.detector_url, auto_download)
        rec_path = ensure_model(cfg.recognizer_path, cfg.recognizer_url, auto_download)
        self.detector = cv2.FaceDetectorYN.create(
            det_path, "", (320, 320), DETECTOR_SCORE_THRESHOLD, DETECTOR_NMS_THRESHOLD, DETECTOR_TOP_K
        )
        self.recognizer = cv2.FaceRecognizerSF.create(rec_path, "")
        self.gallery: List[np.ndarray] = []
        self._recent: Deque[float] = deque(maxlen=cfg.rolling_checks)
        self._last_check = -1e9
        self._self_sims: List[float] = []  # scores of confirmed matches
        self.status = IdentityStatus()
        self.id_check = IdCheckResult()
        logger.info("Identity verification ready")

    def detect_faces(self, image: np.ndarray) -> np.ndarray:
        """Return YuNet detections, one row of 15 values per face."""
        h, w = image.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(image)
        return np.zeros((0, 15), np.float32) if faces is None else faces

    def embed_face(self, image: np.ndarray, face_row: np.ndarray) -> np.ndarray:
        """Return the normalised embedding of a detected face."""
        aligned = self.recognizer.alignCrop(image, face_row)
        feat = self.recognizer.feature(aligned).flatten().astype(np.float64)
        return feat / (np.linalg.norm(feat) + 1e-9)

    def embed_region(self, frame: np.ndarray, box: Box, pad: float = 0.35) -> Optional[np.ndarray]:
        """Return the embedding of the face inside `box`, or None if none can be found."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        if max(bw, bh) < self.cfg.min_face_px:
            return None
        cx1, cy1 = int(max(0, x1 - pad * bw)), int(max(0, y1 - pad * bh))
        cx2, cy2 = int(min(w, x2 + pad * bw)), int(min(h, y2 + pad * bh))
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return None
        faces = self.detect_faces(crop)
        if len(faces) == 0:
            return None
        best = max(faces, key=lambda f: f[2] * f[3])
        return self.embed_face(crop, best)

    def similarity(self, emb: np.ndarray) -> float:
        """Return the highest cosine similarity between `emb` and the gallery."""
        if not self.gallery:
            return 0.0
        return float(max(float(g @ emb) for g in self.gallery))

    def update(
        self,
        frame: np.ndarray,
        face_box: Optional[Box],
        timestamp: float,
        frontal: bool = True,
        single_face: bool = True,
    ) -> IdentityStatus:
        """Enrol or verify the face in `face_box`, at most once per check interval."""
        st = self.status
        if face_box is None or not single_face or timestamp - self._last_check < self.cfg.check_every_seconds:
            return st
        emb = self.embed_region(frame, face_box)
        if emb is None:
            return st
        self._last_check = timestamp

        if not st.enrolled:
            if frontal:
                self.gallery.append(emb)
                if len(self.gallery) >= self.cfg.enroll_samples:
                    st.enrolled = True
                    logger.info(f"Candidate enrolled from {len(self.gallery)} views")
            return st

        sim = self.similarity(emb)
        if not frontal and sim >= self.cfg.non_frontal_mismatch_threshold:
            return st  # a middling score for a turned face is inconclusive
        self._recent.append(sim)
        st.checks += 1
        st.last_similarity = sim
        st.similarities.append(sim)
        st.rolling_similarity = float(np.median(self._recent))
        cut = self.mismatch_cutoff()
        if st.mismatch:  # clears only once the score is clearly above the cut-off
            st.mismatch = st.rolling_similarity < cut + self.cfg.release_margin
        else:
            st.mismatch = len(self._recent) >= 2 and st.rolling_similarity < cut
        if st.mismatch:
            st.mismatch_checks += 1
        else:
            if sim >= cut + self.cfg.release_margin:
                self._self_sims.append(sim)
            if (
                sim >= self.cfg.match_threshold + GALLERY_ADD_MARGIN
                and frontal
                and len(self.gallery) < self.cfg.gallery_size
            ):
                self.gallery.append(emb)
        return st

    def mismatch_cutoff(self) -> float:
        """Return the similarity below which the face counts as someone else.

        Starts at `mismatch_threshold` and adapts to the candidate's own typical score.
        """
        if len(self._self_sims) < 5:
            return self.cfg.mismatch_threshold
        typical = float(np.median(self._self_sims[-60:]))
        return float(
            np.clip(typical - self.cfg.personal_margin, self.cfg.mismatch_threshold, self.cfg.personal_max_threshold)
        )

    def reset_recent(self):
        """Discard recent checks so that a returning person is judged on new evidence."""
        self._recent.clear()
        self.status.mismatch = False

    def check_id_image(self, image: np.ndarray, exclude_box: Optional[Box] = None) -> IdCheckResult:
        """Compare the face on a photo ID with the enrolled candidate.

        `image` can be a photo of the ID or a live frame with the ID held up; in the latter
        case pass the candidate's face box as `exclude_box` so that the ID's face is used.
        """
        res = IdCheckResult(performed=True)
        if not self.gallery:
            res.message = "Candidate not enrolled yet - look at the camera for a few seconds first"
            return res
        faces = self.detect_faces(image)
        if exclude_box is not None and len(faces):
            ex = exclude_box
            faces = np.array(
                [f for f in faces if not (ex[0] <= f[0] + f[2] / 2 <= ex[2] and ex[1] <= f[1] + f[3] / 2 <= ex[3])]
            )
        if len(faces) == 0:
            res.message = "No face found on the ID - hold it closer to the camera"
            return res
        best = max(faces, key=lambda f: f[14] * f[2] * f[3])  # score times area
        res.similarity = self.similarity(self.embed_face(image, best))
        res.match = res.similarity >= self.cfg.match_threshold
        res.message = (
            f"ID photo {'MATCHES' if res.match else 'DOES NOT MATCH'} the candidate "
            f"(similarity {res.similarity:.2f}, threshold {self.cfg.match_threshold:.2f})"
        )
        self.id_check = res
        logger.info(res.message)
        return res
