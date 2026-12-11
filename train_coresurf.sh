#!/bin/bash
# python train_coresurf.py \
#       --dataset-path ./data/selection \
#       --output-dir ./runs/coresurf_v2 \
#       --stage1-epochs 30 --stage2-epochs 30 --batch-size 1 --no-chord-symbols

python train_coresurf.py \
      --dataset-path ./data/selection \
      --output-dir ./runs/coresurf_v2 \
      --stage1-epochs 30 --stage2-epochs 30 --batch-size 1 \
      --no-chord-symbols