"""Export an Ultralytics YOLOv8 / YOLO11 .pt checkpoint to ONNX format."""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO .pt model to ONNX")
    parser.add_argument(
        "--weights",
        default="yolov8n.pt",
        help="Path or name of Ultralytics weights file (e.g. yolov8n.pt, yolo11n.pt, best.pt)",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Square input size")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset version")
    parser.add_argument(
        "--output-dir",
        default="models",
        help="Directory to copy exported .onnx file into",
    )
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    exported_path = Path(
        model.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=args.opset,
            simplify=True,
            dynamic=False,
        )
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / exported_path.name
    if exported_path.resolve() != target.resolve():
        target.write_bytes(exported_path.read_bytes())
    print(f"Exported ONNX model: {target} ({target.stat().st_size / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
