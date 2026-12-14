#!/bin/bash

# python train_coresurf.py \
#       --dataset-path ./data/selection \
#       --output-dir ./runs/coresurf_v5 \
#       --stage1-epochs 5 --stage1-batch-size 16 \
#       --stage2-epochs 3 --stage2-batch-size 2 \
#       --no-chord-symbols

python train_coresurf.py \
      --dataset-path ./data/selection \
      --output-dir ./runs/coresurf_v5 \
      --stage1-epochs 5 --stage1-batch-size 16 \
      --stage2-epochs 3 --stage2-batch-size 2 \
      --no-chord-symbols --resume ./runs/coresurf_v5/best_stage1.pt

# python train_coresurf.py \
#       --dataset-path ./data/selection \
#       --output-dir ./runs/coresurf_v3 \
#       --stage1-epochs 15 --stage1-batch-size 16 \
#       --stage2-epochs 15 --stage2-batch-size 4 \
#       --no-chord-symbols --resume ./runs/coresurf_v3/best_stage1.pt