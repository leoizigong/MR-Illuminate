import cv2
import numpy as np
from skimage import color
import glob
import os

# Derived from https://github.com/mahmoudnafifi/WB_sRGB/tree/master/WB_sRGB_Python/evaluation
def calc_deltaE(source, target, color_chart_area):
  source = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
  target = cv2.cvtColor(target, cv2.COLOR_BGR2RGB)
  source = color.rgb2lab(source)
  target = color.rgb2lab(target)
  source = np.reshape(source, [-1, 3]).astype(np.float32)
  target = np.reshape(target, [-1, 3]).astype(np.float32)
  delta_e = np.sqrt(np.sum(np.power(source - target, 2), 1))
  return sum(delta_e) / (np.shape(delta_e)[0] - color_chart_area)

# Derived from https://github.com/mahmoudnafifi/WB_sRGB/tree/master/WB_sRGB_Python/evaluation
def calc_mae(source, target, color_chart_area):
  source = np.reshape(source, [-1, 3]).astype(np.float32)
  target = np.reshape(target, [-1, 3]).astype(np.float32)
  source_norm = np.sqrt(np.sum(np.power(source, 2), 1))
  target_norm = np.sqrt(np.sum(np.power(target, 2), 1))
  norm = source_norm * target_norm
  L = np.shape(norm)[0]
  inds = norm != 0
  angles = np.sum(source[inds, :] * target[inds, :], 1) / norm[inds]
  angles[angles > 1] = 1
  f = np.arccos(angles)
  f[np.isnan(f)] = 0
  f = f * 180 / np.pi
  return sum(f) / (L - color_chart_area)

# Derived from https://github.com/mahmoudnafifi/WB_sRGB/tree/master/WB_sRGB_Python/evaluation
def calc_mse(source, target, color_chart_area):
    source = np.reshape(source, [-1, 1]).astype(np.float64)
    target = np.reshape(target, [-1, 1]).astype(np.float64)
    mse = np.sum(np.power((source - target), 2))  # Use np.sum, not sum
    return mse / ((np.shape(source)[0]) - color_chart_area)


##############################################################################
# Main evaluation script
##############################################################################

def main():
    methods = {
        "ours": "your-path-here",
    }

    gt_dir = "your-path-here"

    color_chart_area = 58373

    gt_files = sorted(glob.glob(os.path.join(gt_dir, "*.png")))
    if not gt_files:
        raise ValueError(f"No .png files found in ground-truth directory: {gt_dir}")

    final_results = {}

    for method_name, method_dir in methods.items():
        print(f'\nMethod: {method_name}')

        sum_deltaE = 0.0
        sum_mae_val = 0.0
        sum_mse_val = 0.0

        count_images = 0  

        for gt_path in gt_files:
            filename = os.path.basename(gt_path)
            method_path = os.path.join(method_dir, filename)

            gt_img = cv2.imread(gt_path, cv2.IMREAD_COLOR)
            method_img = cv2.imread(method_path, cv2.IMREAD_COLOR)

            if gt_img is None:
                raise FileNotFoundError(f"Could not read ground-truth file: {gt_path}")
            if method_img is None:
                raise FileNotFoundError(f"Could not read method file: {method_path}")

            if method_img.shape[:2] != gt_img.shape[:2]:
                h, w = gt_img.shape[:2]
                method_img = cv2.resize(method_img, (w, h), interpolation=cv2.INTER_AREA)

            de  = calc_deltaE(method_img, gt_img, color_chart_area)
            mae_val = calc_mae(method_img, gt_img, color_chart_area)
            mse_val = calc_mse(method_img, gt_img, color_chart_area)

            sum_deltaE     += de
            sum_mae_val    += mae_val
            sum_mse_val    += mse_val

            count_images += 1

        if count_images == 0:
            raise ValueError(f"No matching images found for method {method_name}")

        avg_deltaE      = sum_deltaE / count_images
        avg_mae         = sum_mae_val / count_images
        avg_mse         = sum_mse_val / count_images

        final_results[method_name] = {
            "deltaE": avg_deltaE,
            "MAE": avg_mae,
            "MSE": avg_mse
        }
        print(f'\nfinal_results: {final_results}')

    for method_name, metrics in final_results.items():
        print(f"Method: {method_name}")
        print(f"  Avg ΔE (CIE76):   {metrics['deltaE']:.4f}")
        print(f"  Avg MAE (deg):    {metrics['MAE']:.4f}")
        print(f"  Avg MSE:          {metrics['MSE']:.4f}")
        print()

if __name__ == "__main__":
    main()