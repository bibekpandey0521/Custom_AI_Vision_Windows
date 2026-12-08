"""
YOLOv8 Nano object detection detection script.

Features:
- Detect objects from single images
- Detect objects from folders
- Optional webcam detection
- Show class names and confidence scores
- Save detected images inside detected_images/
- CPU-only inference
- Custom confidence thresholds via CLI arguments

Usage:
    python detect.py --source "raw_images/mobile_phone/Front.jpeg"
    python detect.py --folder raw_images/test/  # folder detection
    python detect.py --webcam  # webcam detection
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
DETECTED_DIR = BASE_DIR / "detected_images"
MODEL_PATH = BASE_DIR / "runs" / "custom_objects" / "weights" / "best.pt"

CLASS_NAMES = ["headphones", "laptop", "mobile_phone", "person"]

# Default confidence threshold
DEFAULT_CONF = 0.25


def detect_image(model, image_path: Path, conf_threshold: float, show_view: bool = True):
    """Detect objects in a single image."""
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"ERROR: Could not read image: {image_path}")
        return

    # Run CPU-only inference
    results = model.predict(
        source=image,
        conf=conf_threshold,
        imgsz=320,
        verbose=False,
        augment=False,
    )[0]

    # Process results
    annotated = results.plot()  # BGR format for display/saving

    # Print detection results
    if results.boxes is not None:
        header = f"\nDetections in {image_path.name}:"
        print(header)
        counts = {}
        for box in results.boxes:
            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            name = model.names[class_id]
            counts[name] = counts.get(name, 0) + 1
            print(f"  {name}: {confidence * 100:.1f}% confidence")
    else:
        print(f"\nNo objects detected in {image_path.name} (confidence > {conf_threshold * 100:.1f}%)")

    # Save result
    save_path = DETECTED_DIR / f"{image_path.stem}_detected.jpg"
    cv2.imwrite(str(save_path), annotated)
    print(f"Saved result: {save_path}")

    # Display if requested
    if show_view:
        cv2.imshow(f"Detection: {image_path.name}", annotated)
        print("Press any key to close the image window.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def detect_from_folder(model, folder_path: Path, conf_threshold: float):
    """Detect objects from all images in a folder."""
    folder_path = Path(folder_path)
    if not folder_path.exists():
        print(f"ERROR: Folder not found: {folder_path}")
        return

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_files = sorted([
        p for p in folder_path.iterdir()
        if p.is_file() and p.suffix.lower() in image_extensions
    ])

    if not image_files:
        print(f"No image files found in: {folder_path}")
        return

    print(f"Detecting {len(image_files)} image(s) from {folder_path}")

    for image_path in image_files:
        print(f"\n--- Processing: {image_path.name} ---")
        detect_image(model, image_path, conf_threshold, show_view=True)


def detect_from_webcam(model, conf_threshold: float, camera_idx: int = 0):
    """Detect objects from webcam."""
    print(f"Starting webcam detection (camera index {camera_idx})...")
    print("Press 'Q' or 'ESC' to quit.")

    cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        print(f"ERROR: Could not open webcam with index {camera_idx}")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("ERROR: Failed to grab frame.")
            break

        # Run inference
        results = model.predict(
            source=frame,
            conf=conf_threshold,
            imgsz=320,
            verbose=False,
            augment=False,
        )[0]

        annotated = results.plot()

        # Display counts
        if results.boxes is not None:
            counts = {}
            for box in results.boxes:
                class_id = int(box.cls[0].item())
                name = model.names[class_id]
                counts[name] = counts.get(name, 0) + 1
            print(f"\rObjects: {counts}", end="", flush=True)

        cv2.imshow("YOLOv8 Detection - Webcam", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:  # 'q' or ESC
            break

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="YOLOv8 Nano object detection on Windows CPU"
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Path to image file, folder, or webcam index (0 for default webcam)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=DEFAULT_CONF,
        help=f"Confidence threshold (default: {DEFAULT_CONF}, range 0-1)",
    )
    parser.add_argument(
        "--folder",
        action="store_true",
        help="Detect all images in a folder specified by --source",
    )
    parser.add_argument(
        "--webcam",
        action="store_true",
        help="Use webcam for detection",
    )

    args = parser.parse_args()

    # Validate confidence threshold
    if not 0 < args.confidence <= 1:
        print("ERROR: Confidence must be between 0 and 1.")
        sys.exit(1)

    # Load model
    if not MODEL_PATH.exists():
        print(f"ERROR: Model not found: {MODEL_PATH}")
        print("Run train.py first to train a model, or ensure best.pt exists.")
        sys.exit(1)

    print(f"Loading model: {MODEL_PATH}")
    model = YOLO(str(MODEL_PATH))

    source = args.source

    # Determine detection mode
    if args.webcam:
        detect_from_webcam(model, args.confidence, camera_idx=0)
    elif args.folder and source:
        detect_from_folder(Path(source), args.confidence)
    elif source:
        image_path = Path(source)
        if image_path.is_file():
            detect_image(model, image_path, args.confidence)
        elif image_path.is_dir():
            detect_from_folder(image_path, args.confidence)
        else:
            print(f"ERROR: File or folder not found: {source}")
            sys.exit(1)
    else:
        # No source specified - ask user or use first available image
        print("No source specified. Please use --source to specify an image, folder, or --webcam.")
        sys.exit(1)

    print("\nDetection complete.")


if __name__ == "__main__":
    main()