"""
Builds the open-vocabulary object detector used for items COCO cannot name.

YOLO-World detects objects described by text. The text embeddings are computed once
here with CLIP and saved inside the model file, so the interview pipeline runs it
without CLIP installed.

Usage (one-off; needs: pip install git+https://github.com/ultralytics/CLIP.git):
    python tools/build_object_vocabulary.py
    python tools/build_object_vocabulary.py --add "pen" --add "spiral notebook"

Labels you add must also be mapped to a category in config.py
(ObjectPolicyConfig.label_categories) and given a threshold (YOLOConfig.label_thresholds)
to raise alerts.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import MODELS_DIR, default_config  # noqa: E402

DEFAULT_VOCABULARY = [
    "cell phone",
    "tablet",
    "laptop",
    "computer monitor",
    "smartwatch",
    "earbuds",
    "headphones",
    "book",
    "notebook",
    "paper document",
    "sticky note",
    "calculator",
    "person",  # kept so people are not mistaken for other objects
]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="yolov8s-worldv2.pt", help="YOLO-World base weights")
    parser.add_argument("--add", action="append", default=[], help="extra label (repeatable)")
    parser.add_argument("--out", default=default_config().yolo.open_vocab_model)
    args = parser.parse_args()

    from ultralytics import YOLO

    vocabulary = DEFAULT_VOCABULARY + [a for a in args.add if a not in DEFAULT_VOCABULARY]
    model = YOLO(os.path.join(MODELS_DIR, args.base))
    # cache_clip_model=False keeps the 300+ MB CLIP model out of the saved file
    model.model.set_classes(vocabulary, cache_clip_model=False)
    model.model.names = vocabulary
    model.save(args.out)
    print(f"Saved {len(vocabulary)}-label detector to {args.out}")


if __name__ == "__main__":
    main()
