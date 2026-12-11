<h1 align="center">🍋🍎🍏 Fruit3DGS 🍏🍎🍋</h1>
<h2 align="center">Fruit-agnostic counting and localization leveraging semantic-guided 3D Gaussian Splatting and contrastive learning</h2>

<p align="center">
Samuele Mara<sup>a,b,*</sup>, Angelo Moroncelli<sup>a,b</sup>, Marco Maccarini<sup>a,b</sup>, Loris Roveda<sup>a,c</sup><br>
<sub><sup>a</sup> Department of Innovative Technologies, SUPSI, IDSIA, Lugano, Switzerland &nbsp;·&nbsp;
<sup>b</sup> Faculty of Informatics, Università della Svizzera italiana (USI), Lugano, Switzerland &nbsp;·&nbsp;
<sup>c</sup> Department of Mechanical Engineering, Politecnico di Milano, Milan, Italy &nbsp;·&nbsp;
<sup>*</sup> Corresponding author</sub>
</p>

<p align="center">
<b><i>Computers and Electronics in Agriculture</i>, 258 (2027) 112643</b> · Special issue “Agricultural Robotics” · Open access (CC BY 4.0)
</p>

<p align="center">
<a href="https://doi.org/10.1016/j.compag.2026.112643"><img src="https://img.shields.io/badge/Article-10.1016%2Fj.compag.2026.112643-orange?style=for-the-badge" alt="Article (DOI)"></a>
<a href="https://samuelemara.github.io/Fruit3DGS/"><img src="https://img.shields.io/badge/Project-Website-green?style=for-the-badge" alt="Project website"></a>
<img src="https://img.shields.io/badge/Dataset-coming%20soon-lightgrey?style=for-the-badge" alt="Dataset coming soon">
</p>

Code for **Fruit3DGS**: fruit counting and 3D localization from multi-view RGB images with semantic 3D Gaussian Splatting. Method, results and figures are on the [project website](https://samuelemara.github.io/Fruit3DGS/).

---

## ⚙️ Installation

**Requirements:** Linux, an NVIDIA GPU, the CUDA toolkit, and a C++ compiler supported by that toolkit. Our environment is listed under *Tested environment* below.

### 1. Clone with submodules

```bash
git clone --recursive https://github.com/SamueleMara/Fruit3DGS.git
cd Fruit3DGS
```

The rasterizer submodule (`submodules/diff-gaussian-rasterization`, our fork with the semantic and contributor outputs) is referenced over SSH. Without a GitHub SSH key, rewrite the URL before fetching the submodules:

```bash
git config --global url."https://github.com/".insteadOf git@github.com:
git submodule update --init --recursive
```

### 2. Python environment

```bash
conda create -n fruit3dgs python=3.7 -y
conda activate fruit3dgs
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
pip install numpy==1.21.6 scipy==1.7.3 scikit-learn==1.0.2 scikit-optimize==0.10.2 hdbscan==0.8.28 \
            open3d==0.17.0 opencv-python plyfile tqdm matplotlib imageio joblib
```

Optional: install [RAPIDS cuML](https://docs.rapids.ai/install) for GPU DBSCAN. The code falls back to the CPU implementation when it is missing.

### 3. CUDA extensions

```bash
export CUDA_HOME=/usr/local/cuda-11.8          # your CUDA toolkit
pip install submodules/simple-knn submodules/fused-ssim

# Semantic / full-contributor rasterizer, built in place
cd submodules/diff-gaussian-rasterization
CC=gcc-11 CXX=g++-11 NVCC_PREPEND_FLAGS="-ccbin /usr/bin/g++-11" python setup.py build_ext --inplace
cd ../..
export PYTHONPATH=$PWD:$PWD/submodules/diff-gaussian-rasterization
```

The `gcc-11` / `-ccbin` flags are needed when the system compiler is newer than the CUDA toolkit supports. Keep the `PYTHONPATH` export in every shell that runs training.

**Tested environment:** Ubuntu with Python 3.7.12, PyTorch 1.13.1 (CUDA 11.7 wheels), CUDA toolkit 11.8, gcc-11, numpy 1.21.6, scikit-learn 1.0.2, scikit-optimize 0.10.2, hdbscan 0.8.28, open3d 0.17.0 and OpenCV 4.6.0. The article's experiments ran on an NVIDIA RTX 5090 (32 GB).

### Docker (alternative)

```bash
xhost +local:docker

docker run -it   --gpus '"device=all"'   --ipc=host   --memory=110g   --memory-swap=110g   --memory-reservation=90g   -e DISPLAY=$DISPLAY   -e NVIDIA_DRIVER_CAPABILITIES=all   -v /tmp/.X11-unix:/tmp/.X11-unix   -v <path_to_workspace>:/workspace   -p 7007:7007   --name fruit_gs   fruit_gs:latest   /bin/bash
```

## 🚀 Usage

### Data layout

```
<dataset>/
├── images/              # undistorted RGB frames, e.g. rgb_000.png
├── sparse/0/            # COLMAP reconstruction (cameras, images, points3D)
├── masks/               # binary foreground masks, same file names as images/
└── mask_instances/      # instance masks: <frame>_instance_<k>.png
```

### 1. Semantic training

```bash
python train_sem.py   -s <dataset>   --mask_dir <dataset>/masks   --topk_contrib 2   --percent_dense 0.001   --sem_threshold 0.3
```

Semantic-loss options (defaults in `arguments/__init__.py`):

| Flag | Default | Values |
|---|---|---|
| `--semantic_render` | `full` | `full`: every contributor, exact front-to-back compositing (CUDA feature rasterizer) · `topk`: top-K contributor compositing, the formulation described in the article |
| `--semantic_norm` | `coverage` | `coverage`: BCE on S/A (rendered semantics divided by accumulated alpha), weighted by A · `none`: BCE on the clamped render S |
| `--semantic_activation` | `render_sigmoid` | `sigmoid`: per-Gaussian logits, sigmoid applied to each Gaussian before rendering (values stay in [0, 1], cannot cancel along a ray) · `render_sigmoid`: per-Gaussian logits, sigmoid applied to the rendered pixel · `none`: unbounded per-Gaussian values (required by `topk`; `--semantic_norm none` needs `none` or `sigmoid`) |
| `--semantic_init` | `sfm_mask` | SfM points that fall inside the masks start at probability 1, all others at 0.5 |

### 2. Instance embedding and clustering

```bash
python instance_embedding_clustering.py   --colmap_dir <dataset>   --model_dir <model_output>   --mask_dir <dataset>/masks   --mask_inst_dir <dataset>/mask_instances   --cluster_alg dbscan
```

### Tests

```bash
python -m unittest tests.test_feature_rasterizer tests.test_semantic_activation tests.test_semantic_init \
                   tests.test_gaussian_lineage tests.test_rgb_masking tests.test_cfg_args
```

---

## 🙏 Credits

- Built on **3D Gaussian Splatting** by Kerbl et al. ([graphdeco-inria/gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting)). The rasterizer, `simple-knn` and the SIBR viewers come from that project and are subject to its [license](LICENSE.md).
- [fused-ssim](https://github.com/rahul-goel/fused-ssim) for the SSIM loss, [COLMAP](https://colmap.github.io/) for Structure-from-Motion, and [Grounded SAM 2](https://github.com/IDEA-Research/Grounded-SAM-2) (GroundingDINO + SAM 2) for the masks.
- Funding: Swiss National Science Foundation (SNSF), project “VR-HRC: Virtual Reality-based Multi-Human-Multi-Robot Collaboration in Industrial Environments” (grant 235540), and the European Union’s Horizon Europe programme through the European Innovation Council (EIC), project PHYS-EXO (grant agreement No. 101326967).
- Contact: Samuele Mara (IDSIA / SUPSI / USI), [github.com/SamueleMara](https://github.com/SamueleMara).

## 📜 Citation

If you use this code, please cite our article and the original 3DGS paper:

```bibtex
@article{mara2027fruit3dgs,
  title   = {{Fruit3DGS}: Fruit-agnostic counting and localization leveraging
             semantic-guided {3D} {Gaussian} Splatting and contrastive learning},
  author  = {Mara, Samuele and Moroncelli, Angelo and
             Maccarini, Marco and Roveda, Loris},
  journal = {Computers and Electronics in Agriculture},
  volume  = {258},
  pages   = {112643},
  year    = {2027},
  doi     = {10.1016/j.compag.2026.112643},
  url     = {https://doi.org/10.1016/j.compag.2026.112643}
}

@article{kerbl3Dgaussians,
  author  = {Kerbl, Bernhard and Kopanas, Georgios and Leimk{\"u}hler, Thomas and Drettakis, George},
  title   = {3D Gaussian Splatting for Real-Time Radiance Field Rendering},
  journal = {ACM Transactions on Graphics},
  volume  = {42},
  number  = {4},
  year    = {2023}
}
```
