"""
YOLOv8 Nano model validation script.

Features:
- Load trained best.pt model
- Calculate mAP50 and mAP50-95
- Calculate precision and recall
- Generate validation reports
- CPU-only operation
"""

from pathlib import Path
import yaml

import torch

from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "runs" / "custom_objects" / "weights" / "best.pt"
DATA_YAML = BASE_DIR / "dataset" / "data.yaml"


def check_files():
    """Check that model and dataset files exist."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}. "
            f"Run train.py first to train a model."
        )
    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_YAML}. "
            f"Run annotate.py first to create the dataset."
        )


def main():
    print("=" * 60)
    print("YOLOv8 NAIVE OBJECT DETECTION - VALIDATION")
    print("=" * 60)

    check_files()

    print(f"Model: {MODEL_PATH}")
    print(f"Dataset: {DATA_YAML}")

    # Load model for validation
    model = YOLO(str(MODEL_PATH))

    # Run validation with CPU-optimized parameters
    print("\nRunning validation (CPU mode, imgsz=320)...")

    try:
        # val() returns a evals object with metrics
        metrics = model.val(
            data=str(DATA_YAML),
            imgsz=320,
            conf=0.25,
            verbose=False,
        )

        # Extract and display metrics
        print("\n" + "=" * 60)
        print("VALIDATION RESULTS")
        print("=" * 60)

        # mAP50 (the first metric in box.metric is mAP50)
        map50 = metrics.box.map50
        # mAP50-95 (the mean of mAP at different IoU thresholds)
        map50_95 = metrics.box.map

        # Precision and Recall at mAP50
        precision = metrics.box.p
        recall = metrics.box.r

        # Class-wise mAP50
        class_map50 = metrics.box.maps  # mAP50 per class

        print(f"mAP50 (IoU=0.5):  {map50:.4f}")
        print(f"mAP50-95 (IoU=0.5-0.95): {map50_95:.4f}")
        print(f"Precision (P): {precision:.4f}")
        print(f"Recall (R): {recall:.4f}")

        # Class names from data.yaml
        with open(DATA_YAML, "r", encoding="utf-8") as f:
            data_cfg = yaml.safe_load(f)
        class_names = data_cfg.get("names", {})
        # Sort by class ID
        class_names_sorted = [class_names.get(i, f"class_{i}") for i in range(len(class_names))]

        print("\nPer-class mAP50:")
        for i, (name, map_val) in enumerate(zip(class_names_sorted, class_map50)):
            print(f"  {i}: {name} - mAP50: {map_val:.4f}")

        # Summary
        print("\nSummary:")
        if map50 >= 0.5:
            print("  Good detection performance (mAP50 >= 0.5)")
        elif map50 >= 0.3:
            print("  Moderate detection performance (mAP50 0.3-0.5)")
        else:
            print("  Low detection performance (mAP50 < 0.3)")
            print("  Tips: Check annotation quality, increase dataset, adjust imgsz/batch.")

    except Exception as e:
        print(f"\nERROR during validation: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()