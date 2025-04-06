<div align="center">

# AiT: Irregular Multivariate Time Series Forecasting

[![preprint](https://img.shields.io/static/v1?label=arXiv&message=0000.00000&color=B31B1B&logo=arXiv)](https://arxiv.org/abs/0000.00000)
![Visits Badge](https://badges.pufler.dev/visits/ForestsKing/AiT)
![Stars](https://img.shields.io/github/stars/ForestsKing/AiT)
![Forks](https://img.shields.io/github/forks/ForestsKing/AiT)

</div>

## 	Get Started

1. Install Python 3.11.9 and PyTorch 2.3.0.

2. Download datasets and checkpoints from [Google Cloud](https://drive.google.com/drive/folders/1FD_ANSqxGLh_w4iD_6favtb0Sd_fdXiH?usp=sharing). The datasets have been well pre-processed. You can also download the raw data from the official source and pre-process it following the code within the [preprocess](./preprocess/) folder. For MIMIC, because of the [PhysioNet Credentialed Health Data License](https://physionet.org/content/mimiciii/view-dua/1.4/), you need to first request the raw database from [here](https://physionet.org/content/mimiciii/1.4/).

3. You can readily observe the superiority of AiT through the checkpoints we provide:

   ```shell
   bash ./test.sh
   ```

4. You can also retrain AiT independently:

   ```shell
   bash ./run.sh
   ```

## Main Result

## Citation

If you find this repo or our work useful for your research, please consider citing the paper:

```tex
@inproceedings{
  author    = {},
  title     = {},
  booktitle = {},
  year      = {},
}
```

## Acknowledgement

We appreciate the following GitHub repos a lot for their valuable code and efforts.

- [t-PatchGNN](https://github.com/usail-hkust/t-PatchGNN)
- [Neural Flows](https://github.com/mbilos/neural-flows-experiments)

## Contact

If you have any question, please contact [cswang@bupt.edu.cn]().