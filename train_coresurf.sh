#!/bin/bash
python train_coresurf.py \
      --dataset-path ./data/selection \
      --output-dir ./runs/coresurf_v1 \
      --stage1-epochs 30 --stage2-epochs 30 --batch-size 2