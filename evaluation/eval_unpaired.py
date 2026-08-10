from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pyiqa
import torch
import torchvision.transforms as transforms
from PIL import Image, UnidentifiedImageError


logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TO_TENSOR = transforms.ToTensor()
VALID_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

DEFAULT_WORST_SCORE = {
    "ilniqe": 100.0,
    "brisque": 150.0,
}


# ------------------------------------------------------------------
# Dataset configuration
# ------------------------------------------------------------------

DATASETS = {
    "DICM": {
        "method_dir": "your-path-here",
        "original_dir": "your-path-here",
        "num_imgs": 44,
    },
    "LIME": {
        "method_dir": "your-path-here",
        "original_dir": "your-path-here",
        "num_imgs": 10,
    },
    "MEF": {
        "method_dir": "your-path-here",
        "original_dir": "your-path-here",
        "num_imgs": 79,
    },
    "NPE": {
        "method_dir": "your-path-here",
        "original_dir": "your-path-here",
        "num_imgs": 75,
    },
    "VV": {
        "method_dir": "your-path-here",
        "original_dir": "your-path-here",
        "num_imgs": 24,
    },
}


def list_images(directory: Path) -> Dict[str, Path]:
    """Return a mapping from filename to path for supported image files."""
    images: Dict[str, Path] = {}

    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in VALID_IMAGE_SUFFIXES:
            images[path.name] = path

    return images


def load_rgb(path: Path) -> Image.Image:
    """Load an image and convert it to RGB."""
    try:
        with Image.open(path) as img:
            return img.convert("RGB")
    except UnidentifiedImageError as error:
        raise RuntimeError(f"Cannot read image: {path}") from error


def to_tensor(img: Image.Image) -> torch.Tensor:
    """Convert a PIL image to a BCHW tensor on the evaluation device."""
    return TO_TENSOR(img).unsqueeze(0).to(DEVICE)


def build_metrics():
    """Initialize ILNIQE and BRISQUE metrics."""
    ilniqe = pyiqa.create_metric("ilniqe", device=DEVICE)
    brisque = pyiqa.create_metric("brisque", device=DEVICE)

    print(f"\nILNIQE (lower better): {ilniqe.lower_better} range: {ilniqe.score_range}")
    print(f"\nBRISQUE (lower better): {brisque.lower_better} range: {brisque.score_range}")

    return ilniqe, brisque


def compute_metric_with_default(metric, tensor: torch.Tensor, metric_name: str, filename: str) -> float:
    """
    Compute a metric score, falling back to a predefined worst score if evaluation fails.
    """
    default_score = DEFAULT_WORST_SCORE[metric_name]

    try:
        return float(metric(tensor).item())
    except Exception as error:
        logging.warning(
            "Failed processing %s for %s: %s. Using default worst score %.4f.",
            filename,
            metric_name.upper(),
            error,
            default_score,
        )
        return default_score


def evaluate_dataset(name: str, info: Dict, ilniqe_metric, brisque_metric) -> None:
    """Evaluate a single dataset."""
    method_dir = Path(info["method_dir"])
    original_dir = Path(info["original_dir"])
    expected = info["num_imgs"]

    if not method_dir.is_dir():
        logging.warning("Missing method directory: %s", method_dir)
        return

    if not original_dir.is_dir():
        logging.warning("Missing original directory: %s", original_dir)
        return

    method_images = list_images(method_dir)
    original_images = list_images(original_dir)

    if len(method_images) != expected:
        logging.warning(
            "Dataset %s output count mismatch (%d found, expected %d)",
            name,
            len(method_images),
            expected,
        )

    ilniqe_scores: List[float] = []
    brisque_scores: List[float] = []

    for filename, output_path in method_images.items():
        original_path = original_images.get(filename)

        if original_path is None:
            logging.warning(
                "Skipping %s: no matching original image found.",
                filename,
            )
            continue

        ilniqe_value = DEFAULT_WORST_SCORE["ilniqe"]
        brisque_value = DEFAULT_WORST_SCORE["brisque"]

        try:
            output_img = load_rgb(output_path)
            original_img = load_rgb(original_path)

            output_img = output_img.resize(original_img.size, Image.LANCZOS)
            tensor = to_tensor(output_img)

            ilniqe_value = compute_metric_with_default(
                ilniqe_metric,
                tensor,
                "ilniqe",
                filename,
            )
            brisque_value = compute_metric_with_default(
                brisque_metric,
                tensor,
                "brisque",
                filename,
            )

        except Exception as error:
            logging.warning(
                "Failed loading or preprocessing %s: %s. Using default worst scores.",
                filename,
                error,
            )

        ilniqe_scores.append(ilniqe_value)
        brisque_scores.append(brisque_value)

    if not ilniqe_scores:
        logging.warning("No valid images processed for dataset %s", name)
        return

    print(f"\nDATASET: {name}")
    print(f"#Images Evaluated: {len(ilniqe_scores)} / {expected}")
    print(f"ILNIQE:  {np.mean(ilniqe_scores):.4f} (lower is better)")
    print(f"BRISQUE: {np.mean(brisque_scores):.4f} (lower is better)")


def main() -> None:
    ilniqe_metric, brisque_metric = build_metrics()

    print("\n=================================================")
    print("Evaluating Method Outputs")
    print("=================================================")

    for dataset_name, dataset_info in DATASETS.items():
        evaluate_dataset(dataset_name, dataset_info, ilniqe_metric, brisque_metric)


if __name__ == "__main__":
    main()