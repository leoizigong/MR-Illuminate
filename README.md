<div align="center">

<h2>MR. Illuminate: Zero-Shot Low-Light Image Enhancement with Diffusion Prior</h2>

<div>
    <a href='https://github.com/joshua-cho-story/' target='_blank'>Joshua Cho</a>&emsp;
    <a href='https://saraaghajanzadeh.github.io/' target='_blank'>Sara Aghajanzadeh</a>&emsp;
    <a href='https://zzhu.vision/' target='_blank'>Zhen Zhu</a>&emsp;
    <a href='http://luthuli.cs.uiuc.edu/~daf/' target='_blank'>D. A. Forsyth</a>
</div>
<div>
    University of Illinois Urbana-Champaign&emsp; 
</div>

<div> <h4 align="center"> <a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Cho_MR._Illuminate_Zero-Shot_Low-Light_Image_Enhancement_with_Diffusion_Prior_CVPR_2026_paper.pdf" target="_blank">[Paper]</a> <a href="https://openaccess.thecvf.com/content/CVPR2026/supplemental/Cho_MR._Illuminate_Zero-Shot_CVPR_2026_supplemental.pdf" target="_blank">[Supplementary]</a> </h4> </div>


</div>

<p align="center">
  <img src="assets/background.png" width="100%" alt="MR. Illuminate Banner">
</p>

<br>


## :mega: Updates
:star: **08/10/2026**: Code is released.



## ⚙️ Setup
```
conda create -n MRIlluminate python=3.9
conda activate MRIlluminate
pip install -r requirements.txt
```


## 🚀 Launch
```
python main.py --checkpoint_path vae-ckpt/main-epoch=00-step=7000.ckpt
```


## 📝 Citation
```
@InProceedings{Cho_2026_CVPR,
    author    = {Cho, Joshua and Aghajanzadeh, Sara and Zhu, Zhen and Forsyth, David},
    title     = {MR. Illuminate: Zero-Shot Low-Light Image Enhancement with Diffusion Prior},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    year      = {2026},
    pages     = {8460--8470}
}
```
