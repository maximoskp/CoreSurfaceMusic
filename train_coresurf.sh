#!/bin/bash
# python train_coresurf.py \
#       --dataset-path ./data/selection \
#       --output-dir ./runs/coresurf_v2 \
#       --stage1-epochs 30 --stage2-epochs 30 --batch-size 1 --no-chord-symbols

python train_coresurf.py \
      --dataset-path ./data/selection \
      --output-dir ./runs/coresurf_v3 \
      --stage1-epochs 0 --stage2-epochs 30 --batch-size 4 \
      --no-chord-symbols --resume ./runs/coresurf_v3/best_stage1.pt