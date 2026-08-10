from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from skimage import img_as_float


LOGGER = logging.getLogger(__name__)

VALID_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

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


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(message)s",
    )

# Derived from https://github.com/zsyOAOA/noise_est_ICCV2015/blob/master/noise_estimation.py
def im2patch(im: np.ndarray, pch_size, stride=1) -> np.ndarray:
    """Transform an image tensor into patches."""
    if isinstance(pch_size, tuple):
        pch_h, pch_w = pch_size
    elif isinstance(pch_size, int):
        pch_h = pch_w = pch_size
    else:
        raise ValueError("`pch_size` must be an integer or a tuple of two integers.")

    if isinstance(stride, tuple):
        stride_h, stride_w = stride
    elif isinstance(stride, int):
        stride_h = stride_w = stride
    else:
        raise ValueError("`stride` must be an integer or a tuple of two integers.")

    channels, height, width = im.shape
    num_h = len(range(0, height - pch_h + 1, stride_h))
    num_w = len(range(0, width - pch_w + 1, stride_w))
    num_patches = num_h * num_w

    patches = np.zeros((channels, pch_h * pch_w, num_patches), dtype=im.dtype)

    patch_index = 0
    for row in range(pch_h):
        for col in range(pch_w):
            temp = im[
                :,
                row : height - pch_h + row + 1 : stride_h,
                col : width - pch_w + col + 1 : stride_w,
            ]
            patches[:, patch_index, :] = temp.reshape((channels, num_patches))
            patch_index += 1

    return patches.reshape((channels, pch_h, pch_w, num_patches))

# Derived from https://github.com/zsyOAOA/noise_est_ICCV2015/blob/master/noise_estimation.py
def noise_estimate(im: np.ndarray, pch_size: int = 8) -> float:
    """Estimate image noise level."""
    if im.ndim == 3:
        im = im.transpose((2, 0, 1))
    else:
        im = np.expand_dims(im, axis=0)

    patches = im2patch(im, pch_size, 3)
    num_patches = patches.shape[3]
    patches = patches.reshape((-1, num_patches))
    dim = patches.shape[0]

    mean_vector = patches.mean(axis=1, keepdims=True)
    centered = patches - mean_vector
    covariance = np.matmul(centered, centered.transpose()) / num_patches

    eigenvalues, _ = np.linalg.eigh(covariance)
    eigenvalues.sort()

    for idx in range(-1, -dim - 1, -1):
        tau = np.mean(eigenvalues[:idx])
        if np.sum(eigenvalues[:idx] > tau) == np.sum(eigenvalues[:idx] < tau):
            return float(np.sqrt(tau))

    return float("nan")


def list_images(directory: Path) -> Dict[str, Path]:
    """Return a mapping from filename to image path."""
    images: Dict[str, Path] = {}

    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in VALID_IMAGE_SUFFIXES:
            images[path.name] = path

    return images


def load_rgb_image(path: Path) -> Image.Image:
    """Load an image and convert it to RGB."""
    try:
        with Image.open(path) as image:
            return image.convert("RGB")
    except UnidentifiedImageError as error:
        raise RuntimeError(f"Cannot read image: {path}") from error


def estimate_image_noise_255(method_path: Path, original_path: Path) -> float:
    """Estimate image noise after resizing the enhanced image to the original size."""
    output_image = load_rgb_image(method_path)
    original_image = load_rgb_image(original_path)

    resized_output = output_image.resize(original_image.size, Image.LANCZOS)
    resized_output_np = np.array(resized_output)

    # Convert to float image in [0, 1]
    resized_output_float = img_as_float(resized_output_np)

    estimated_std = noise_estimate(resized_output_float, pch_size=8)
    if np.isnan(estimated_std):
        return float("nan")

    return float(estimated_std * 255.0)


def evaluate_dataset(dataset_name: str, info: Dict[str, object]) -> float:
    """Evaluate one dataset and return the dataset-level mean noise score."""
    method_dir = Path(str(info["method_dir"]))
    original_dir = Path(str(info["original_dir"]))
    expected_count = int(info["num_imgs"])

    if not method_dir.is_dir():
        LOGGER.warning("Missing method directory for %s: %s", dataset_name, method_dir)
        return float("nan")

    if not original_dir.is_dir():
        LOGGER.warning("Missing original directory for %s: %s", dataset_name, original_dir)
        return float("nan")

    method_images = list_images(method_dir)
    original_images = list_images(original_dir)

    if len(method_images) != expected_count or len(original_images) != expected_count:
        LOGGER.warning(
            "Dataset '%s' image count mismatch. Method: %d, Original: %d, Expected: %d",
            dataset_name,
            len(method_images),
            len(original_images),
            expected_count,
        )

    noise_values: List[float] = []

    for filename, method_path in method_images.items():
        original_path = original_images.get(filename)

        if original_path is None:
            LOGGER.warning(
                "Skipping %s/%s: no matching original image found.",
                dataset_name,
                filename,
            )
            continue

        try:
            estimated_noise = estimate_image_noise_255(method_path, original_path)
            if np.isnan(estimated_noise):
                LOGGER.warning(
                    "Noise estimation returned NaN for %s/%s.",
                    dataset_name,
                    filename,
                )
                continue

            noise_values.append(estimated_noise)

        except Exception as error:
            LOGGER.warning(
                "Failed processing %s/%s: %s",
                dataset_name,
                filename,
                error,
            )
            continue

    if not noise_values:
        LOGGER.warning("No valid images processed for dataset %s.", dataset_name)
        return float("nan")

    dataset_mean = float(np.mean(noise_values))

    print(f"\nDATASET: {dataset_name}")
    print(f"#Images Evaluated: {len(noise_values)} / {expected_count}")
    print(f"Noise (std): {dataset_mean:.4f}")

    return dataset_mean


def main() -> None:
    configure_logging()

    print("\n=================================================")
    print("Estimating Noise for Method Outputs")
    print("=================================================")

    total_expected_images = sum(int(info["num_imgs"]) for info in DATASETS.values())
    weighted_sum = 0.0
    any_dataset_nan = False

    for dataset_name, dataset_info in DATASETS.items():
        dataset_mean = evaluate_dataset(dataset_name, dataset_info)

        if np.isnan(dataset_mean):
            any_dataset_nan = True
            continue

        weighted_sum += dataset_mean * int(dataset_info["num_imgs"])

    if any_dataset_nan:
        final_noise = float("nan")
    else:
        final_noise = weighted_sum / float(total_expected_images)

    print("\n=================================================")
    print("Final Result")
    print("=================================================")
    print(f"Weighted Noise (std): {final_noise:.4f}" if not np.isnan(final_noise) else "Weighted Noise (std): nan")


if __name__ == "__main__":
    main()