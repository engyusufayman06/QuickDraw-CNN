<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0284c7,50:4f46e5,100:0d1117&height=120&section=header&text=QuickDraw-CNN&fontSize=42&fontColor=f8fafc&animation=fadeIn&fontAlignY=42&desc=3D-Visualized%20Deep%20Convolutional%20Doodle%20Classifier&descAlignY=70&descSize=16" width="100%" />

<img src="docs/assets/hero_3d_cnn_banner.jpg" alt="QuickDraw-CNN 3D Convolutional Neural Network Banner" width="100%" />

<br/>

<a href="https://git.io/typing-svg">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=23&duration=2800&pause=900&color=38BDF8&center=true&vCenter=true&width=860&lines=Real-Time+Hand-Drawn+Doodle+Classifier+%7C+Quick%2C+Draw!;Lead+Author%3A+Yusuf+Ayman+Abdelraouf+Mohamed+Tolba;50%2C000+Bitmaps+%7C+Shift-Robust+CNN+%7C+3D+Latent+Galaxy;WebGL+Three.js+Explorer+%7C+Saliency+Maps+%7C+Gradio+Live+Pad" alt="Typing SVG" />
</a>

<br/>

<p>
  <a href="https://colab.research.google.com/github/engyusufayman06/QuickDraw-CNN/blob/main/notebooks/QuickDraw_CNN_Lab.ipynb"><img src="https://img.shields.io/badge/Open%20in-Google%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open in Colab" /></a>
  <a href="https://engyusufayman06.github.io/QuickDraw-CNN/"><img src="https://img.shields.io/badge/Launch-3D%20Interactive%20Site-38BDF8?style=for-the-badge&logo=threedotjs&logoColor=white" alt="Launch 3D Site" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-34D399?style=for-the-badge&logo=opensourceinitiative&logoColor=white" alt="MIT License" /></a>
</p>

<p>
  <img src="https://img.shields.io/github/stars/engyusufayman06/QuickDraw-CNN?style=flat-square&logo=github&color=38bdf8" alt="GitHub Stars" />
  <img src="https://img.shields.io/github/forks/engyusufayman06/QuickDraw-CNN?style=flat-square&logo=git&color=818cf8" alt="GitHub Forks" />
  <img src="https://img.shields.io/github/last-commit/engyusufayman06/QuickDraw-CNN?style=flat-square&color=c084fc" alt="Last Commit" />
  <img src="https://img.shields.io/github/repo-size/engyusufayman06/QuickDraw-CNN?style=flat-square&color=34d399" alt="Repo Size" />
  <a href="https://github.com/engyusufayman06/QuickDraw-CNN/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/engyusufayman06/QuickDraw-CNN/ci.yml?style=flat-square&label=CI%20Tests" alt="CI Tests" /></a>
  <img src="https://img.shields.io/badge/Peak%20Acc-91.06%25-10b981?style=flat-square" alt="Peak Accuracy 91.06%" />
  <img src="https://img.shields.io/badge/4px%20Shift%20Acc-85.43%25-f59e0b?style=flat-square" alt="4px Shift Accuracy 85.43%" />
</p>

<p>
  <a href="#overview">Overview</a> ·
  <a href="#tech-stack">Tech Stack</a> ·
  <a href="#dataset">Dataset</a> ·
  <a href="#convolutional-mechanics--shift-robustness">Conv2D &amp; Shift Test</a> ·
  <a href="#architecture--tensor-inspector">Architecture</a> ·
  <a href="#saliency-interpretability">Saliency</a> ·
  <a href="#3d-latent-galaxy--live-demos">3D &amp; Live Demo</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#contributors">Contributors</a> ·
  <a href="#citation">Citation</a>
</p>

</div>

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:0d1117,50:38bdf8,100:0d1117&height=2" width="100%" />

## Overview

**QuickDraw-CNN** is an end-to-end computer vision and interpretability suite — led by **Yusuf Ayman Abdelraouf Mohamed Tolba** — trained on **50,000 hand-drawn `28×28` bitmaps** from [Google's Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset). It combines modular Keras architectures (`src/`), spatial translation stress testing (`0 / 2 / 4 px` shifts solved with `RandomTranslation`), gradient-based **Saliency Maps**, a **360° Interactive 3D Latent Galaxy**, a **Live Gradio Sketchpad**, and a **WebGL Three.js 3D Architecture Explorer** hosted directly on GitHub Pages.

<table>
  <tr>
    <td align="center" width="25%">
      <h3>50,000</h3>
      <sub><b>28×28 Doodle Bitmaps</b><br/>10 Curated Classes × 5,000</sub>
    </td>
    <td align="center" width="25%">
      <h3>91.06% / 85.43%</h3>
      <sub><b>Peak 0 px &amp; 4 px Shift Acc</b><br/>Drop cut 11.8x via <code>RandomTranslation</code></sub>
    </td>
    <td align="center" width="25%">
      <h3>Explainable AI</h3>
      <sub><b>Gradient Saliency Maps</b><br/>+ Overfitting Diagnostics</sub>
    </td>
    <td align="center" width="25%">
      <h3>3D + Live</h3>
      <sub><b>WebGL Three.js · Plotly 3D</b><br/>+ Gradio Live Sketchpad</sub>
    </td>
  </tr>
</table>

> [!IMPORTANT]
> **Anti-Leakage Pipeline:** The stratified 80/20 `train_test_split` executes strictly *before* pixel scaling (`÷ 255.0`), reshaping, or computing training statistics.

---

## Tech Stack

<div align="center">
  <img src="https://skillicons.dev/icons?i=python,tensorflow,sklearn,threejs,html,css,js,git,github&theme=dark" alt="Tech Stack Icons" />
</div>

<br/>

<div align="center">
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/Plotly%203D-3F4F75?style=flat-square&logo=plotly&logoColor=white" />
  <img src="https://img.shields.io/badge/Gradio-FF7C00?style=flat-square&logo=gradio&logoColor=white" />
  <img src="https://img.shields.io/badge/Jupyter%20%2F%20Colab-F37626?style=flat-square&logo=jupyter&logoColor=white" />
</div>

---

## Dataset

Ten visually diverse — yet strategically confusable — categories were curated from Quick, Draw! (`apple`, `car`, `cat`, `clock`, `dog`, `fish`, `house`, `star`, `tree`, `umbrella`), including naturally overlapping silhouettes such as `cat` vs. `dog` and `apple` vs. `clock`.

<div align="center">
  <img src="docs/assets/doodle_samples_banner.png" alt="QuickDraw-CNN 10 Selected Classes" width="96%" />
  <br/><br/>
  <img src="docs/assets/doodle_morph_reel.gif" alt="Live Dataset Stream Across 10 Classes" width="94%" />
  <br/><br/>
  <img src="docs/assets/pixel_heatmap_matrix.png" alt="10 Human Archetypes Mean Thermal Blueprint" width="96%" />
</div>

<br/>

### Quantitative Dataset Analytics (Computed from All 50,000 Bitmaps)

<div align="center">
  <img src="docs/assets/ink_density_distributions.png" alt="Ink Coverage Violin Distribution Across 10 Classes" width="96%" />
  <br/><br/>
  <img src="docs/assets/class_similarity_matrix.png" alt="Inter-Class Cosine Similarity Matrix" width="84%" />
  <br/><br/>
  <img src="docs/assets/pca_variance_scree.png" alt="PCA Cumulative Explained Variance Scree Curve" width="96%" />
</div>

<br/>

### Per-Class Statistical Profile (Computed from Raw Bitmaps)

| ID | Class | Train | Test | Mean Ink Area | Mean Intensity (`0-1`) | Sparse (`<30 px`) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0` | **apple** | `4,000` | `1,000` | `25.9%` | `0.148` | `0` |
| `1` | **car** | `4,000` | `1,000` | `27.5%` | `0.167` | `0` |
| `2` | **cat** | `4,000` | `1,000` | `33.1%` | `0.199` | `0` |
| `3` | **clock** | `4,000` | `1,000` | `31.4%` | `0.175` | `0` |
| `4` | **dog** | `4,000` | `1,000` | `30.0%` | `0.181` | `0` |
| `5` | **fish** | `4,000` | `1,000` | `25.1%` | `0.144` | `0` |
| `6` | **house** | `4,000` | `1,000` | `29.5%` | `0.173` | `0` |
| `7` | **star** | `4,000` | `1,000` | `28.6%` | `0.172` | `0` |
| `8` | **tree** | `4,000` | `1,000` | `29.0%` | `0.173` | `0` |
| `9` | **umbrella** | `4,000` | `1,000` | `25.7%` | `0.149` | `0` |

<details>
<summary><b>Preprocessing &amp; Data Quality Audit Notes</b></summary>

- **Zero Missing Values:** Verified `0` `NaN` entries across all `50,000 × 784` raw `uint8` pixels before splitting.
- **Split-First Scaling:** Stratified `80% / 20%` split (`40,000` train / `10,000` test) runs before scaling `÷ 255.0` and reshaping to `(28, 28, 1)`.
- **Natural Class Overlap:** Rounded classes (`apple`, `clock`) and four-legged/eared sketches (`cat`, `dog`) exhibit the highest structural similarity, making per-class Recall and Confusion Matrix analysis essential.

</details>

---

## Convolutional Mechanics & Shift Robustness

While fully connected MLPs bind weights to fixed `(r, c)` coordinates, **Convolutional Neural Networks** sweep shared `3×3` filters across the canvas to extract local edges regardless of position. Both live animations below are rendered directly from real Quick, Draw! bitmaps:

<div align="center">
  <img src="docs/assets/cnn_filter_scan.gif" alt="Live 3x3 Conv2D Edge Filter Scan" width="92%" />
  <br/><br/>
  <img src="docs/assets/learned_filters_xray.gif" alt="16-Channel Conv2D Layer 1 X-Ray Feature Maps" width="96%" />
  <br/><br/>
  <img src="docs/assets/shift_test_demo.gif" alt="Live Spatial Shift Stress Test 0px to 4px" width="92%" />
  <br/><br/>
  <img src="docs/assets/shift_battle_live.gif" alt="Live Shift-Attack Battle Standard vs Shift-Robust CNN" width="96%" />
</div>

---

## Architecture & Tensor Inspector

<div align="center">
  <img src="docs/assets/feature_pyramid_3d.gif" alt="3D Tensor Dimension Flow" width="92%" />
  <br/><br/>
  <img src="docs/assets/neuron_wave_inference.gif" alt="Real-Time Neural Forward-Pass Wave" width="96%" />
</div>

<br/>

```mermaid
flowchart LR
    A["Raw Quick, Draw!<br/>50,000 x (28x28 uint8)"] --> B["Stratified Split<br/>80% Train / 20% Test"]
    B --> C["Scale & Reshape<br/>div 255.0 -> (28, 28, 1)"]
    C --> D["RandomTranslation<br/>+/-15% Shift Aug (Train)"]
    D --> E["Conv2D(16, 3x3)<br/>+ MaxPooling2D(2x2)"]
    E --> F["Conv2D(32, 3x3)<br/>+ MaxPooling2D(2x2)"]
    F --> G["Flatten -> Dense(64)<br/>64-D Embeddings"]
    G --> H["Dense(10, Softmax)<br/>Class Probabilities"]
    G -.-> I["Plotly 3D t-SNE<br/>Latent Galaxy"]
    H -.-> J["Saliency Maps +<br/>Gradio Live Pad"]
```

<details>
<summary><b>Interactive Layer-by-Layer Tensor Inspector (Shapes &amp; Parameters)</b></summary>

| Stage | Layer | Output Shape | Parameters | Role |
| :--- | :--- | :---: | :---: | :--- |
| **Input** | `Input` + `RandomTranslation(0.15)` | `(28, 28, 1)` | `0` | Shift augmentation active during training only |
| **Block 1** | `Conv2D(16, 3×3, same, ReLU)` | `(28, 28, 16)` | `160` | Low-level stroke &amp; edge detectors |
| **Pool 1** | `MaxPooling2D(2×2)` | `(14, 14, 16)` | `0` | 2× spatial downsampling &amp; local invariance |
| **Block 2** | `Conv2D(32, 3×3, same, ReLU)` | `(14, 14, 32)` | `4,640` | Mid-level corners, curves &amp; shape motifs |
| **Pool 2** | `MaxPooling2D(2×2)` | `(7, 7, 32)` | `0` | Spatial compression to `1,568` features |
| **Head** | `Flatten` → `Dense(64, ReLU)` | `(64,)` | `100,416` | Compact 64-D latent embedding space |
| **Output** | `Dense(10, Softmax)` | `(10,)` | `650` | Calibrated 10-class probability distribution |

</details>

---

## Saliency Interpretability

To inspect *why* models fail on ambiguous sketches, we compute gradient saliency maps (`|∂score / ∂pixel|`) via `tf.GradientTape()` and pair them with an overfitting-vs-regularization diagnostic comparing unregularized networks against `Dropout(0.4) + L2(1e-4) + EarlyStopping`.

<div align="center">
  <img src="docs/assets/saliency_laser_sweep.gif" alt="Gradient Saliency Laser Sweep" width="92%" />
  <br/><br/>
  <img src="docs/assets/overfitting_fix_demo.gif" alt="Overfitting vs Regularized Loss Curves" width="92%" />
</div>

---

## 3D Latent Galaxy & Live Demos

<div align="center">
  <img src="docs/assets/latent_3d_spin.gif" alt="360 Degree Rotating 3D Quick Draw Embedding Galaxy" width="90%" />
  <br/><br/>
  <img src="docs/assets/latent_space_3d_showcase.jpg" alt="3D Latent Space Concept Render" width="90%" />
</div>

<br/>

<table>
  <tr>
    <td width="50%" valign="top">
      <h4>Interactive 3D Latent Space (Plotly)</h4>
      Projects 64-D penultimate CNN embeddings for 1,500 test doodles into a rotatable 3D t-SNE galaxy, highlighting the <b>5 hardest misclassifications</b> as crimson diamonds along class boundaries.
    </td>
    <td width="50%" valign="top">
      <h4>Interactive Neural Workbench (<code>docs/index.html</code>)</h4>
      Live at <a href="https://engyusufayman06.github.io/QuickDraw-CNN/"><b>engyusufayman06.github.io/QuickDraw-CNN</b></a> — draw live in the browser with <b>real JS neural inference</b>, run the <b>0 -> 4 px Shift-Attack Battle</b>, explore all <b>1,510 real Colab 3D t-SNE points</b>, and launch the Cinematic 3D Fly-Through.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h4>Gradient Saliency Error Analysis</h4>
      Computes <code>|∂score / ∂pixel|</code> via <code>tf.GradientTape()</code> to overlay heatmaps on the 5 highest-confidence misclassifications, pinpointing the exact strokes that misled the network.
    </td>
    <td width="50%" valign="top">
      <h4>Gradio Live Sketchpad (Side-by-Side)</h4>
      Draw any of the 10 classes live (centered <i>or</i> off-center) to compare the <b>Standard 2-Block CNN</b> against the <b>Shift-Robust <code>RandomTranslation</code> CNN</b> with live Top-3 probabilities.
    </td>
  </tr>
</table>

---

## Benchmarks, Comparisons & Experimental Results

Every experiment below was executed end-to-end on **Google Colab GPU (`TensorFlow 2.21.0`)**, isolating **a single hyperparameter** per run and comparing directly against both non-deep-learning baselines (`DummyClassifier` and linear `SGDClassifier`).

<div align="center">
  <img src="docs/assets/real_shift_benchmark.png" alt="Verified Colab GPU Shift Robustness and Per-Class Recall Results" width="96%" />
  <br/><br/>
  <img src="docs/assets/params_vs_depth_chart.png" alt="Model Parameter Footprint Comparison" width="94%" />
  <br/><br/>
  <img src="docs/assets/error_forensics_board.png" alt="Per-Class Precision Recall F1 and Top-5 Error Forensics" width="96%" />
  <br/><br/>
  <img src="docs/assets/cat_vs_dog_forensics.gif" alt="Cat vs Dog Overlap and Stroke Delta Forensics" width="96%" />
</div>

### 1. Master Model & Shift-Test Comparison Table (Verified Colab GPU Run)

| Experiment Suite | Model Configuration | Parameters | Test Acc (`0 px`) | Shift `2 px` | Shift `4 px` | Drop (`0 -> 4 px`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1** | `DummyClassifier` (Most Frequent) | `0` | `10.00%` | `10.00%` | `10.00%` | `0.00%` |
| **Baseline 2** | Linear `SGDClassifier` (`log_loss`) | `7,850` | `76.70%` | `36.33%` | `9.77%` | `-66.93%` |
| **Core MLP** | Dense (`128 -> 64 -> 10`, Adam `1e-3`) | `109,386` | `84.02%` | `52.78%` | `15.41%` | `-68.61%` |
| **Core CNN** | 1-Block CNN (`16f`, Dense `64`, Adam `1e-3`) | `201,578` | `90.29%` | `72.64%` | `24.50%` | `-65.79%` |
| **Exp (a): Width** | 1-Block CNN (`16f`, Dense `32`) | `100,874` | `89.61%` | `69.09%` | `24.63%` | `-64.98%` |
| **Exp (a): Width** | 1-Block CNN (`16f`, Dense `256`) | `805,802` | `90.23%` | `68.10%` | `22.15%` | `-68.08%` |
| **Exp (b): Optim** | 1-Block CNN (`16f`, `SGD lr=0.01`) | `201,578` | `82.07%` | `46.88%` | `10.70%` | `-71.37%` |
| **Exp (b): LR** | 1-Block CNN (`16f`, `Adam lr=0.0002`) | `201,578` | `89.13%` | `66.92%` | `19.56%` | `-69.57%` |
| **Exp (c): Filters** | 1-Block CNN (`8` filters, Dense `64`) | `101,146` | `89.14%` | `66.48%` | `24.30%` | `-64.84%` |
| **Exp (c): Depth** | 2-Block CNN (`16 + 32` filters, Dense `64`) | `105,866` | **`91.06%`** | `80.77%` | `31.57%` | `-59.49%` |
| **Shift-Robust Fix** | **2-Block CNN + `RandomTranslation(0.15)`** | **`105,866`** | **`91.01%`** | **`90.10%`** | **`85.43%`** | **`-5.58%`** |

### 2. Dense MLP vs. Convolutional Architecture Trade-Offs

| Dimension | Dense MLP (`128 -> 64`) | 2-Block CNN (`16 + 32f`) | 2-Block CNN + `RandomTranslation` |
| :--- | :--- | :--- | :--- |
| **Trainable Parameters** | `109,386` | `105,866` | `105,866` (zero inference overhead) |
| **Centered Test Acc (`0 px`)** | `84.02%` | **`91.06%`** | `91.01%` |
| **Shifted Test Acc (`4 px`)** | `15.41%` (`-68.61%` drop) | `31.57%` (`-59.49%` drop) | **`85.43%`** (`-5.58%` drop) |
| **Spatial Inductive Bias** | None (flattened 784-D vector) | Shared `3×3` local filters + `2×2` pooling | Shared filters + learned shift invariance |

### 3. Overfitting vs. Regularization Comparison (Verified Run)

| Variant | Architecture | Parameters | Regularization | Onset Epoch | Final Train Acc | Val Acc | Gen. Gap (`Train - Val`) | Test Acc (`0 px`) |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Unregularized** | Dense `512 -> 512 -> 256 -> 10` | `798,474` | None (`20` epochs) | `Epoch 4` | `100.00%` | `83.70%` | **`+16.30%`** | `83.25%` |
| **Regularized Fix** | Dense `512 -> 512 -> 256 -> 10` | `798,474` | `Dropout(0.4/0.3)` + `L2(1e-4)` + `EarlyStopping` | Controlled (`Epoch 7` best) | `87.16%` | `82.85%` | **`+4.31%`** | `82.60%` |

### 4. External Internet Samples Audit (`load_image` Pipeline — `3 / 3` Correct)

| Sample File | True Class | Predicted Class | Confidence | Top-3 Probabilities | Outcome |
| :--- | :---: | :---: | :---: | :--- | :---: |
| `data/external/test_star.png` | `star` | `star` | **`99.7%`** | `star (99.7%)`, `fish (0.3%)`, `tree (0.0%)` | **PASS** |
| `data/external/test_house.png` | `house` | `house` | **`52.4%`** | `house (52.4%)`, `umbrella (12.5%)`, `tree (11.0%)` | **PASS** |
| `data/external/test_apple.png` | `apple` | `apple` | **`71.4%`** | `apple (71.4%)`, `clock (28.6%)`, `dog (0.0%)` | **PASS** |

<details>
<summary><b>Per-Class Diagnostics &amp; Top Confused Pair (10,000 Test Doodles)</b></summary>

- **Baseline 1-Block CNN Overall Test Accuracy:** `90.29%` (Macro F1: `0.9033`).
- **Highest Recall Classes:** `apple` (`96.00%`), `clock` (`95.90%`), `car` (`95.70%`), `umbrella` (`94.50%`), `house` (`93.60%`).
- **Hardest Classes:** `dog` (`78.70%`) and `cat` (`74.80%`).
- **Most Confused Pair:** **`cat` <-> `dog`** (`235` total confusions: `163` `cat -> dog`, `72` `dog -> cat`) — directly confirming the `0.97` pre-training Cosine Similarity prediction in the Dataset Analytics matrix above.

</details>

### 5. Key Engineering Takeaways

1. **Spatial Depth Beats Raw Width:** The 2-Block CNN (`105,866` params) achieves **`91.06%`** centered accuracy — beating the 8× larger Dense-256 1-Block CNN (`805,802` params, `90.23%`) while using nearly **half** the parameters of the 1-Block 16-filter baseline (`201,578` params).
2. **`RandomTranslation` Cuts Shift Collapse by 11.8×:** Standard `MaxPooling2D` alone still drops `-59.49%` under a `4 px` shift (`31.57%`), whereas training-time `RandomTranslation(0.15)` rockets `4 px` accuracy to **`85.43%`** (only `-5.58%` drop) with **zero** extra parameters at inference.
3. **Regularization Cuts Overfitting Gap Nearly 4×:** Pairing `Dropout + L2 + EarlyStopping` slashes the oversized MLP's generalization gap from `+16.30%` (memorizing `100.00%` of training data) down to `+4.31%` while restoring optimal weights at Epoch 7.
4. **Polarity & Domain Alignment Unlock Real-World Generalization:** Matching Quick, Draw!'s white-on-black polarity (`x = 1 - x`) yields **`3 / 3` correct predictions** on unseen internet drawings (`star 99.7%`, `apple 71.4%`, `house 52.4%`).

---

## Quick Start

<div align="center">
  <img src="docs/assets/terminal_cli_demo.gif" alt="QuickDraw-CNN CLI Quick Start Demo" width="92%" />
</div>

<br/>

```bash
git clone https://github.com/engyusufayman06/QuickDraw-CNN.git
cd QuickDraw-CNN
pip install -r requirements.txt
jupyter notebook notebooks/QuickDraw_CNN_Lab.ipynb
```

> [!TIP]
> **1-Click Colab & Live 3D Site:** Launch the notebook directly via the **Open in Google Colab** badge above (T4 GPU recommended), or enable **Settings → Pages → Branch: `main` / `/docs`** to serve `docs/index.html` at `https://engyusufayman06.github.io/QuickDraw-CNN/`.

<details>
<summary><b>View Full Repository Tree</b></summary>

```text
QuickDraw-CNN/
├── README.md                          # Flagship 3D-visualized project landing page
├── LICENSE                            # MIT License
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Clean ML & Jupyter ignore rules
├── notebooks/
│   └── QuickDraw_CNN_Lab.ipynb        # End-to-end runnable Colab notebook (32 cells)
├── src/
│   ├── __init__.py
│   ├── data_loader.py                 # Quick, Draw! downloader, split-first prep & load_image
│   ├── models.py                      # Dense, CNN, sweep & shift-robust model builders
│   └── evaluate.py                    # Shift test (0/2/4 px), Saliency Maps & 64-D embeddings
├── data/
│   ├── raw/                           # 10 official 28×28 Quick, Draw! .npy files
│   └── external/                      # 3 external internet drawings + sources.json
├── docs/
│   ├── index.html                     # WebGL Three.js 3D CNN Explorer (GitHub Pages)
│   ├── ARCHITECTURE_NOTES.md          # Key engineering & design notes
│   └── assets/                        # 3D banners, benchmark charts & 7 animated GIFs
└── .github/
    └── ISSUE_TEMPLATE/bug_report.md   # Standardized issue template
```

</details>

---

## Contributors

| # | Contributor | Role &amp; Key Contributions |
| :-: | :--- | :--- |
| **1** | **Yusuf Ayman Abdelraouf Mohamed Tolba** | **Project Lead** · Core CNN Architecture, Shift-Test Benchmarking, 3D Latent Galaxy, Three.js WebGL Site &amp; Gradio Live Demo |
| **2** | **Abdullah Mamdouh Mohamed Abdelkader Farag** | Dataset curation (10 Quick, Draw! categories), exploratory audit &amp; data quality checks |
| **3** | **Waleed Saeed Ibrahim El-Feky** | Leak-free split-first pipeline, pixel scaling/reshaping (`src/data_loader.py`) &amp; shift helpers |
| **4** | **Samir Hesham Samir Mohamed** | Non-deep-learning baselines (`DummyClassifier` &amp; `SGDClassifier`) &amp; cross-model benchmarking |
| **5** | **Mohamed Samir Ahmed El-Sharkawy** | Per-class diagnostics (10×10 Confusion Matrix, per-class Recall &amp; top confused pairs) |
| **6** | **Abdelrahman Sameh Mokhtar El-Adawy** | Overfitting diagnostics, regularization suite (`Dropout`, `L2`, `EarlyStopping`) &amp; learning curves |
| **7** | **Moamen Ahmed Mansour Gobara** | Controlled capacity sweeps (`32 / 64 / 256` units) &amp; optimizer/LR benchmarks (`SGD` vs. `Adam`) |
| **8** | **Ziad Tamer Ragab Mohamed Hefny** | Filter/depth ablation (`8` vs. `16` filters, 2-block CNN, `RandomTranslation`) &amp; master results table |
| **9** | **Bishoy Osama Rafla Saad** | External internet sample testing (`load_image` polarity check) &amp; Gradient Saliency Error Analysis |

---

## Citation

If you reference or build upon this repository, you can cite it as:

```bibtex
@misc{tolba2026quickdrawcnn,
  author       = {Tolba, Yusuf Ayman Abdelraouf Mohamed and Contributors},
  title        = {QuickDraw-CNN: 3D-Visualized Shift-Robust Convolutional Doodle Classifier},
  year         = {2026},
  publisher    = {GitHub},
  journal      = {GitHub repository},
  howpublished = {\url{https://github.com/engyusufayman06/QuickDraw-CNN}}
}
```

<div align="right">
  <sub><a href="#overview">Back to top</a></sub>
</div>

<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0d1117,50:4f46e5,100:0284c7&height=115&section=footer&text=QuickDraw-CNN%20%C2%B7%20Yusuf%20Ayman&fontSize=20&fontColor=f8fafc&fontAlignY=72" width="100%" />
</div>
