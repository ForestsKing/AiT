<div align="center">

# AiT: Irregular Multivariate Time Series Forecasting

[![Paper](https://img.shields.io/badge/Paper-IEEE%20TBD-00629B)](https://doi.org/10.1109/TBDATA.2026.3757420)
[![Datasets](https://img.shields.io/badge/Datasets-Google%20Drive-34A853?logo=googledrive&logoColor=white)](https://drive.google.com/drive/folders/1u4ljzMVDvdf_mDfKsUjBkyt0kJjyMBN4)
[![Checkpoints](https://img.shields.io/badge/Checkpoints-Google%20Drive-4285F4?logo=googledrive&logoColor=white)](https://drive.google.com/drive/folders/1A01ctq8E399gh4qABY3DdtEnBNVjplf7)

</div>

## ✨ Introduction

Large-scale sensing, clinical, transportation, energy, and climate systems often produce irregular multivariate time series with sparse observations, heterogeneous sampling intervals, and asynchronous variables. Forecasting at externally supplied future query coordinates requires a model to accommodate variable observation lengths and time locations while retaining efficient variable interaction. We present AiT (Adaptive inverted Transformer), whose ALinear (Adaptive Linear) module generates sample-adaptive temporal weights from observation or query coordinates. More precisely, ALinear is time-conditioned attention pooling without value projection. Available observation or query coordinates generate the corresponding keys or queries, the fixed-shape counterpart may use learned default slots, and the unprojected inputs serve as values. The name “Linear” therefore denotes only the final weighted-sum output form and not equivalence to an unrestricted affine layer or to DLinear. AiT uses ALinear to encode variable-length histories and decode query-conditioned forecasts, and applies Transformer blocks over the resulting variable tokens to model cross-variable relationships. The evaluation on four public irregular forecasting datasets examines prediction accuracy and computational efficiency, while controlled protocols are specified for temporal-design, scalability, missingness, and statistical analyses.

![Figure 2. The overall framework of AiT, including the ALinear temporal encoder and predictor and the Transformer spatial encoder.](image/framework.png)

## 📊 Results

Table II compares AiT with 25 baselines on PhysioNet, MIMIC, Activity, and USHCN. AiT records the lowest MSE and MAE on all four benchmarks in this comparison.

![Table II. Forecasting MSE and MAE for AiT and 25 baselines on four irregular multivariate time series benchmarks.](image/results.png)

## 🚀 Usage

Run the following commands from the repository root.

### Environment

The paper reports Python 3.10.13 and PyTorch 2.1.2.

```bash
conda create -n ait python=3.10.13
conda activate ait
python -m pip install torch==2.1.2 "numpy<2" scikit-learn einops tqdm
```

### Preparation

#### Datasets and Checkpoints

Download the [preprocessed datasets](https://drive.google.com/drive/folders/1u4ljzMVDvdf_mDfKsUjBkyt0kJjyMBN4) and [released checkpoints](https://drive.google.com/drive/folders/1A01ctq8E399gh4qABY3DdtEnBNVjplf7) from Google Drive. Place the files in the following directories.

```text
dataset/
├── Activity.pt
├── MIMIC.pt
├── PhysioNet.pt
└── USHCN.pt

checkpoint/
├── Activity_hl3000_pl1000_d64_h4_l3_0/checkpoint.pth
├── MIMIC_hl24_pl24_d64_h4_l3_0/checkpoint.pth
├── PhysioNet_hl24_pl24_d64_h4_l3_0/checkpoint.pth
└── USHCN_hl24_pl1_d64_h4_l3_0/checkpoint.pth
```

To prepare the datasets from raw data, use the notebooks in [`preprocess/`](preprocess/). For the raw MIMIC-III database, request access through [PhysioNet](https://physionet.org/content/mimiciii/1.4/) under its [Credentialed Health Data License](https://physionet.org/content/mimiciii/view-dua/1.4/).

### 1. Training

Train AiT from scratch and evaluate it on all four datasets.

```bash
bash run.sh
```

### 2. Evaluation

Evaluate the released checkpoints on all four datasets.

```bash
bash test.sh
```

Both scripts append test MSE and MAE to `result.txt`. Training saves checkpoints in `checkpoint/` by default. To train a single dataset or use custom paths, pass the dataset arguments from [`run.sh`](run.sh) to [`main.py`](main.py), which accepts `--data_path` and `--save_path`.

## 📁 Repository Structure

```text
AiT/
├── data/
│   ├── dataset.py          # Historical windows and forecast targets
│   └── collate.py          # Batch padding, masking, and normalization
├── model/
│   ├── layer.py            # ALinear module
│   └── model.py            # AiT architecture
├── solver/
│   └── solver.py           # Training and evaluation loop
├── preprocess/             # Dataset preparation notebooks
├── utils/                  # Metrics, seeding, and early stopping
├── image/
│   ├── framework.png       # Model architecture from Figure 2
│   └── results.png         # Benchmark results from Table II
├── main.py                 # Training and evaluation entry point
├── run.sh                  # Train and evaluate on all four datasets
└── test.sh                 # Evaluate the released checkpoints
```

## 📝 Citation

If you use AiT in your research, please cite our paper.

```bibtex
@article{AiT,
  author  = {Chengsen Wang and Qi Qi and Bo He and Haifeng Sun and Zirui Zhuang and Jingyu Wang},
  title   = {Adaptive Linear Networks for Irregular Multivariate Time Series Forecasting in Big Data Systems},
  journal = {IEEE Transactions on Big Data},
  year    = {2026},
}
```

## 📪 Contact

For questions about the paper, datasets, checkpoints, or code, please [open a GitHub issue](https://github.com/ForestsKing/AiT/issues) or email [cswang@bupt.edu.cn](mailto:cswang@bupt.edu.cn).

## Acknowledgments

Our code draws on the following projects.

- [t-PatchGNN](https://github.com/usail-hkust/t-PatchGNN)
- [Neural Flows](https://github.com/mbilos/neural-flows-experiments)
