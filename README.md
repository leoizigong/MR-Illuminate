<div align="center">

<h2>MR. Illuminate: Zero-Shot Low-Light Image Enhancement with Diffusion Prior</h2>

<div>
    <a href='https://github.com/joshua-cho-story/' target='_blank'>Joshua Cho</a>&emsp;
    <a href='https://saraaghajanzadeh.github.io/' target='_blank'>Sara Aghajanzadeh</a>&emsp;
    <a href='https://zzhu.vision/' target='_blank'>Zhen Zhu</a>&emsp;
    <a href='http://luthuli.cs.uiuc.edu/~daf/' target='_blank'>D. A. Forsyth</a>
</div>
<div>
    University of Illinois Urbana-Champaign
</div>

<h4>
    <a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Cho_MR._Illuminate_Zero-Shot_Low-Light_Image_Enhancement_with_Diffusion_Prior_CVPR_2026_paper.pdf" target="_blank">Paper</a>
    |
    <a href="https://openaccess.thecvf.com/content/CVPR2026/supplemental/Cho_MR._Illuminate_Zero-Shot_CVPR_2026_supplemental.pdf" target="_blank">Supplementary</a>
</h4>

</div>

<p align="center">
  <img src="assets/background.png" width="100%" alt="MR. Illuminate Banner">
</p>


## News

- **2026-08-10**: Code is released.

## Installation

Create the environment and install dependencies:

```bash
conda create -n MRIlluminate python=3.9
conda activate MRIlluminate
pip install -r requirements.txt
```


## Checkpoints

Download `main-epoch=00-step=7000.ckpt` from the QuadPrior checkpoint folder and place it at:

```text
vae-ckpt/main-epoch=00-step=7000.ckpt
```

The expected layout is:

```text
MR-Illuminate/
├── main.py
├── vae-ckpt/
│   ├── README.md
│   └── main-epoch=00-step=7000.ckpt
└── testset-small/
    ├── input/
    ├── input-scaled/
    ├── ours/
    └── gt/
```

## Quick Start

Run MR. Illuminate on the provided small test set:

```bash
python main.py --checkpoint_path vae-ckpt/main-epoch=00-step=7000.ckpt
```

By default, this reads images from:

```text
testset-small/input
```

and writes outputs to:

```text
output/output
output/input-scaled
```

`output/output` contains MR. Illuminate results. `output/input-scaled` contains the brightness-scaled input baseline used for comparison.

## Custom Inference

Use your own input directory and output locations:

```bash
python main.py \
  --checkpoint_path vae-ckpt/main-epoch=00-step=7000.ckpt \
  --img_dir_path /path/to/low_light_images \
  --save_dir /path/to/enhanced_outputs \
  --scaled_save_dir /path/to/scaled_inputs
```

Supported input formats are `.png`, `.jpg`, and `.jpeg`.


## Evaluation

Evaluation scripts are provided in `evaluation/`.

### Paired Evaluation

Use this for paired datasets with ground-truth images, such as LOL, LSRW, MIT-Adobe FiveK, or SID-style pairs:

```bash
python evaluation/eval_paired.py \
  --input_dir /path/to/enhanced_outputs \
  --ground_truth_dir /path/to/ground_truth \
  --device cuda
```

This reports PSNR, SSIM, and LPIPS. Filenames must match exactly between the input and ground-truth directories.

### Unpaired Evaluation

`evaluation/eval_unpaired.py` reports no-reference image-quality scores including ILNIQE and BRISQUE. Edit the `DATASETS` dictionary in the script to set each `method_dir` and `original_dir`.

```bash
python evaluation/eval_unpaired.py
```

`original_dir` is used for filename matching and resizing, not as paired ground truth.

### Noise Estimation

`evaluation/eval_noise_estimation.py` estimates noise levels for method outputs. Edit the `DATASETS` dictionary in the script before running:

```bash
python evaluation/eval_noise_estimation.py
```

### Auto White-Balance Evaluation

`evaluation/eval_awb.py` evaluates auto white-balance correction with Delta E, MAE, and MSE. Set `methods` and `gt_dir` in the script before running:

```bash
python evaluation/eval_awb.py
```

## Reproducing Paper Results

The paper evaluates MR. Illuminate on paired, unpaired, and auto white-balance benchmarks.

- **Paired LLIE**: LOL, LSRW, MIT-Adobe FiveK, SID.
- **Unpaired LLIE**: DICM, LIME, MEF, NPE, VV.
- **Auto white balance**: CUBE+.



## Acknowledgements

This repository builds on code and models from Stable Diffusion, Hugging Face Diffusers, PnP-diffusers, and QuadPrior. Code in `finetuned_vae/` and `ldm/` is sourced from the QuadPrior repository.


## Citation

If you find this work useful, please cite:

```bibtex
@InProceedings{Cho_2026_CVPR,
    author    = {Cho, Joshua and Aghajanzadeh, Sara and Zhu, Zhen and Forsyth, David},
    title     = {MR. Illuminate: Zero-Shot Low-Light Image Enhancement with Diffusion Prior},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    year      = {2026},
    pages     = {8460--8470}
}
```
