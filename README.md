# DBKNet

Official implementation of:

**DBKNet: A Dual-Encoder KAN Segmentation Network for Joint Extraction of Photovoltaic Power Stations and Impervious Surfaces in Arid Regions**

## Overview

DBKNet is a semantic segmentation model for joint extraction of
photovoltaic power stations and impervious surfaces from six-band
Landsat imagery.

Classes:

- 0: Background
- 1: Impervious surface
- 2: Photovoltaic power station
- 255: Ignore index

DBKNet integrates:

- ResNetV1c local-feature encoder
- BiFormer Tiny global-context encoder
- ConvSwinMerge cross-branch fusion
- KAN-based multi-scale decoder
- D2T TransformerBlock contextual enhancement

## Framework

This repository is developed based on MMSegmentation v0.29.1.
It contains the custom modules, configurations, preprocessing
scripts, training scripts, inference scripts, and evaluation
materials used in the paper.

## Main Files

- my_config/base_all.py: formal DBKNet configuration
- mmseg/models/segmentors/dual_encoder_decoder.py: dual-encoder segmentor
- mmseg/models/backbones/biformer_tiny.py: BiFormer Tiny encoder
- mmseg/models/decode_heads/kan_head_dual.py: DBKNet decoding head
- mmseg/models/decode_heads/ukan.py: custom fusion and enhancement modules
- tools/train.py: model training
- tools/test.py: model evaluation

## Environment

The main environment is recorded in environment_paper.txt.

- Python 3.10.20
- PyTorch 2.0.1+cu118
- TorchVision 0.15.2+cu118
- MMCV-Full 1.7.2
- MMSegmentation 0.29.1

## Dataset Structure

Expected structure:

    datasets
    ├─ train
    │  ├─ images
    │  └─ labels
    └─ test
       ├─ images
       └─ labels

The input images are six-band GeoTIFF files.

Label values:

- 0: Background
- 1: Impervious surface
- 2: Photovoltaic power station
- 255: Ignored or uncertain pixel

## Training

Run:

    python tools/train.py my_config/base_all.py --seed 0

## Evaluation

Run:

    python tools/test.py my_config/base_all.py path/to/DBKNet_iter_10000.pth --eval mIoU mDice mFscore

## Pretrained Weights and Logs

Repository:

    

Release v1.0.0:

    

The Release contains the formal checkpoint, logs, labels,
spatial split files, and reproducibility metadata.

## Reproducibility Materials

The repository and Release provide:

- annotation protocol
- class statistics
- training and test file lists
- sample-coordinate metadata
- random seed information
- cross-temporal validation metadata
- Zhongwei external-validation metadata
- formal training logs
- trained DBKNet weights

## Acknowledgment

This repository is developed based on MMSegmentation v0.29.1
from OpenMMLab. Original copyright and license notices are retained.

## Citation

Please cite the DBKNet paper when using this code or model.

## License

Apache License 2.0.

