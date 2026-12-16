#!/bin/bash

# python train_coresurf.py \
#     --dataset-path ./data/selection \
#     --output-dir ./runs/coresurf_v2 \
#     --stage1-epochs 2 --stage1-batch-size 16 \
#     --stage2-epochs 1 --stage2-batch-size 2 \
#     --stage3-epochs 1 --stage3-batch-size 2 \
#     --stage4-epochs 1 --stage4-batch-size 2 \
#     --stage5-epochs 1 --stage5-batch-size 2 \
#     --no_chord_symbols \
#     --resume ./runs/coresurf_v2/last.pt

python train_coresurf.py \
    --dataset-path ./data/selection \
    --output-dir ./runs/coresurf_v6 \
    --stage1-epochs 2 --stage1-batch-size 16 \
    --stage2-epochs 1 --stage2-batch-size 2 \
    --stage3-epochs 1 --stage3-batch-size 2 \
    --stage4-epochs 1 --stage4-batch-size 2 \
    --stage5-epochs 1 --stage5-batch-size 2 \
    --no-chord-symbols