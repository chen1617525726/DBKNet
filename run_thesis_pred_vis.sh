#!/bin/bash
set -e

python predict_save_all.py \
  --config_path ./my_config/fcn_resnet18.py \
  --checkpoint ./work_dirs/jiaxin_rerun_20260501/fcn_resnet18/iter_10000.pth \
  --model_name fcn_resnet18 \
  --device cuda:0

python predict_save_all.py \
  --config_path ./my_config/unet.py \
  --checkpoint ./work_dirs/jiaxin_rerun_20260501/unet/iter_10000.pth \
  --model_name unet \
  --device cuda:0

python predict_save_all.py \
  --config_path ./my_config/pspnet.py \
  --checkpoint ./work_dirs/jiaxin_rerun_20260501/pspnet/iter_10000.pth \
  --model_name pspnet \
  --device cuda:0

python predict_save_all.py \
  --config_path ./my_config/deeplabv3plus.py \
  --checkpoint ./work_dirs/jiaxin_rerun_20260501/deeplabv3plus/iter_10000.pth \
  --model_name deeplabv3plus \
  --device cuda:0

python predict_save_all.py \
  --config_path ./my_config/segformer.py \
  --checkpoint ./work_dirs/jiaxin_rerun_20260501/segformer/iter_10000.pth \
  --model_name segformer \
  --device cuda:0

python predict_save_all.py \
  --config_path ./my_config/pidnet.py \
  --checkpoint ./work_dirs/jiaxin_rerun_20260501/pidnet/iter_10000.pth \
  --model_name pidnet \
  --device cuda:0

python predict_save_all.py \
  --config_path ./my_config/base_all.py \
  --checkpoint ./work_dirs/jiaxin_rerun_20260501/base_all/iter_10000.pth \
  --model_name dbknet \
  --device cuda:0
