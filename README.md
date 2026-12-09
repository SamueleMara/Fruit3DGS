# 🍋🍎🍏 Fruit3DGS 🍏🍎🍋
## Fruit-agnostic counting and localization leveraging semantic-guided 3D Gaussian Splatting and contrastive learning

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
<a href="https://samuelemara.github.io/Fruit3DGS/assets/docs/Fruit3DGS_CEA_2027.pdf"><img src="https://img.shields.io/badge/Paper-PDF-red?style=for-the-badge" alt="PDF"></a>
<img src="https://img.shields.io/badge/Dataset-coming%20soon-lightgrey?style=for-the-badge" alt="Dataset coming soon">
</p>

<p align="center">
<img src="assets/graphical_abstract.png" width="1000">
</p>

---

## 📌 Overview

**Fruit3DGS** reconstructs, counts and localizes fruits from **unordered multi-view RGB images**, without fruit-specific templates, size priors or per-scene clustering tuning.

- Each 3D Gaussian carries a **semantic logit** and a **contrastive instance embedding**, supervised by text-prompted binary and instance masks from Grounded SAM 2.
- Foreground Gaussians are grouped by a **seeded microcluster-merge** procedure on an embedding-augmented *k*NN graph, with hyperparameters selected by **Bayesian optimization**.
- Every cluster is one fruit: it gives the count and a **3D oriented bounding box** (JSON) for robotic picking.

**Key results.** Over **14 counting datasets** and **8 localization scenes** (28 ground-truth fruits), Fruit3DGS reaches the lowest mean localization error on seven scenes, with a scene-level average of **4.74 cm**. That is **44.2% lower** than the strongest baseline (FruitNeRF++ features + HDBSCAN, 8.49 cm). Rendering stays real-time, as in vanilla 3DGS.

More figures, ablations and limitations are on the [project website](https://samuelemara.github.io/Fruit3DGS/).

## 🏗 Method

<p align="center">
<img src="docs/assets/images/Fruit3DGS_pipeline.png" width="1000">
</p>

1. **Data preparation.** COLMAP registers the unposed RGB frames. Grounded SAM 2 turns a text prompt (e.g. “lemons”) into per-view binary foreground masks and fruit instance masks.
2. **Semantic embedding** (`train_sem.py`). A per-Gaussian semantic logit is rendered with the RGB compositing weights and supervised with BCE against the foreground masks, jointly with the photometric loss.
3. **Instance embedding.** A per-Gaussian embedding is trained with an InfoNCE pixel loss, semantic-gated *k*NN smoothness, appearance coupling and centroid attraction.
4. **Clustering & OBBs** (`instance_embedding_clustering.py`). Seeded microclusters are merged by IoU, Bayesian optimization selects the hyperparameters, and each instance is exported as a 3D OBB.

## 📊 Results

<p align="center">
<img src="docs/assets/images/Fruit3DGS_results.png" width="1000">
</p>

### Fruit counting (14 datasets)

Bold marks the lowest absolute count error. The HDBSCAN-based baselines report their best values from manual scene-specific tuning, while Fruit3DGS selects its hyperparameters automatically. “–” means FruitNeRF++–HDBSCAN produced no valid count.

| Dataset | GT | FruitNeRF (original) | FruitNeRF + HDBSCAN | FruitNeRF++ + HDBSCAN | **Fruit3DGS (ours)** |
|---|---:|---:|---:|---:|---:|
| Tree01 | 179 | **173** | 0 | **173** | 187 |
| Tree02 | 113 | **112** | 0 | 116 | 108 |
| Tree03 | 291 | 264 | 0 | 123 | **273** |
| Fuji-SfM | 1455 | **1459** | 0 | 0 | 1445 |
| Brandenburg | 3293 | 0 | 85 | – | **2227** |
| Lemons | 3 | 124 | 7 | 8 | **3** |
| Sunflowers | 5 | 109 | 0 | – | **6** |
| Multi-Fruit | 6 | 18 | 31 | 11 | **7** |
| Apricot | 2 | 36 | 3 | 4 | **2** |
| Avocado | 2 | 198 | 39 | 3 | **2** |
| Mango | 2 | 81 | 8 | **2** | **2** |
| Multi-Fruit 2 | 8 | 66 | 17 | 9 | **8** |
| Multi-Fruit 3 | 4 | 42 | **4** | **4** | **4** |
| Peach | 1 | 81 | 4 | 3 | **1** |

On the four established apple benchmarks, the published FruitLangGS counts are 173 (Tree01), 110 (Tree02), 287 (Tree03) and 1443 (Fuji-SfM).

### Metric 3D localization (8 scenes, 28 fruits)

Errors are in cm, mean ± sample standard deviation over the fruits matched one-to-one (Hungarian assignment on OBB centers). Bold marks the lowest mean per scene. The standard deviations describe variability among fruits within a scene, not run-to-run variability.

| Scene | FruitNeRF (original) | FruitNeRF + HDBSCAN | FruitNeRF++ + HDBSCAN | **Fruit3DGS (ours)** |
|---|---:|---:|---:|---:|
| Apricot | 25.96 ± 3.50 | 66.46 ± 12.15 | 5.10 ± 3.61 | **1.68 ± 0.58** |
| Avocado | 21.86 ± 6.74 | 24.47 ± 3.12 | 16.97 ± 8.11 | **7.47 ± 1.13** |
| Mango | 40.02 ± 3.64 | 63.23 ± 0.35 | **3.35 ± 0.38** | 3.80 ± 0.15 |
| Multi-Fruit 2 | 23.57 ± 10.25 | 54.11 ± 9.49 | 10.42 ± 15.40 | **6.04 ± 1.68** |
| Multi-Fruit 3 | 24.28 ± 11.30 | 60.86 ± 8.72 | 9.99 ± 4.19 | **4.10 ± 1.32** |
| Peach | 24.26 ± 0.00 | 53.18 ± 0.00 | 5.16 ± 0.00 | **5.00 ± 0.00** |
| Lemons | 52.94 ± 7.02 | 66.92 ± 1.75 | 8.31 ± 3.94 | **6.40 ± 1.03** |
| Multi-Fruit | 29.40 ± 5.42 | 59.80 ± 12.47 | 8.65 ± 7.76 | **3.41 ± 1.44** |
| **Scene average** | 30.29 | 56.13 | 8.49 | **4.74** |

Peach contains a single fruit, so its standard deviation of 0.00 is a convention. The 95% confidence interval of the Fruit3DGS scene average is [3.18, 6.30] cm.

## 📦 Dataset

**Coming soon.** The Fruit3DGS localization dataset will provide multi-view RGB captures of the eight localization scenes, camera intrinsics and extrinsics, the 28 ground-truth 3D fruit positions, and the robotic acquisition setup (Franka Emika Panda with an end-effector-mounted Intel RealSense D405).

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
| `--semantic_activation` | `render_sigmoid` | `render_sigmoid`: per-Gaussian logits, sigmoid applied to the rendered pixel · `none`: per-Gaussian probabilities (required by `topk` and by `--semantic_norm none`) |
| `--semantic_init` | `sfm_mask` | SfM points that fall inside the masks start at probability 1, all others at 0.5 |

### 2. Instance embedding and clustering

```bash
python instance_embedding_clustering.py   --colmap_dir <dataset>   --model_dir <model_output>   --mask_dir <dataset>/masks   --mask_inst_dir <dataset>/mask_instances   --cluster_alg dbscan
```

### Tests

```bash
python -m unittest tests.test_feature_rasterizer tests.test_semantic_activation tests.test_semantic_init \
                   tests.test_gaussian_lineage tests.test_rgb_masking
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
