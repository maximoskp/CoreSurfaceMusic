#!/usr/bin/env python3
"""Train CoreSurf in two consecutive stages.

Stage 1.1 (core reconstruction)
-------------------------------
* Core encoder receives complete core streams on context bars and a single
  MASK_None token on selected target bars.
* Surface encoder receives MASK_None on every real bar and its temporal
  contribution is suppressed.
* Core decoder is trained only on selected target bars.
* Surface encoder and surface decoder are frozen.

Stage 1.2 (surface reconstruction conditioned on core)
------------------------------------------------------
* Core encoder receives complete core streams and is frozen.
* Surface encoder receives complete surface streams on context bars and a
  single MASK_None token on selected target bars.
* Surface decoder is conditioned on the current bar's Core ... Surface
  prefix. Previous-bar surface context is stripped from the dataset batches.
* Surface decoder is trained only on selected target bars.
* Core encoder and core decoder are frozen.

Caption embeddings are precomputed and stored in each dataset row as a
one-dimensional vector. The collator batches them before training.

Example:
  python train_coresurf.py \
      --dataset-path ./encoded_dataset \
      --output-dir ./runs/coresurf_v1 \
      --stage1-epochs 30 --stage1-batch-size 16 \
      --stage2-epochs 30 --stage2-batch-size 4

The dataset path must be a Hugging Face DatasetDict saved with save_to_disk()
and contain train, validation, and test splits. Each piece must contain
piece_id, caption, caption_embedding, num_bars, and bars, with each bar
already processed by REMIPlusTokenizer.encode_bar().
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from datasets import load_from_disk

from utils.tokenizer import build_remi_plus_tokenizer
from utils.datasetUtils import make_coresurf_dataloaders
from models.coresurf_models import build_coresurf_model


# ---------------------------------------------------------------------------
# Reproducibility and small utilities
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
# end set_seed

def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
# end seed_worker

def count_trainable_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
# end count_trainable_parameters

def set_requires_grad(module: nn.Module, enabled: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = enabled
# end set_requires_grad

def move_batch_to_device(batch: dict, device: torch.device) -> dict:
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device, non_blocking=True) if torch.is_tensor(value) else value
    return moved
# end move_batch_to_device

def get_caption_embeddings(batch: dict, device: torch.device) -> torch.Tensor:
    embeddings = batch["caption_embeddings"]
    if embeddings.ndim != 2:
        raise ValueError(
            "Expected caption_embeddings with shape [batch_size, embedding_dim], "
            f"got {tuple(embeddings.shape)}"
        )
    return embeddings.to(device, non_blocking=True)
# end get_caption_embeddings

# ---------------------------------------------------------------------------
# Bar masking
# ---------------------------------------------------------------------------


def sample_target_bars(bar_mask: torch.Tensor, ratio: float,
                       generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Sample target bars independently per piece.

    At least one real bar is selected. If a piece has >=2 bars, at least one
    bar is left visible as context. The mask is deterministic in validation
    when the caller supplies a seeded generator.
    """
    if not (0.0 < ratio < 1.0):
        raise ValueError("mask ratio must be strictly between 0 and 1")

    targets = torch.zeros_like(bar_mask, dtype=torch.bool)
    batch_size = bar_mask.shape[0]

    for b in range(batch_size):
        valid = torch.nonzero(bar_mask[b], as_tuple=False).flatten()
        n = int(valid.numel())
        if n == 0:
            continue
        n_target = max(1, int(round(n * ratio)))
        if n >= 2:
            n_target = min(n_target, n - 1)
        else:
            n_target = 1

        permutation = torch.randperm(n, generator=generator, device=valid.device)
        selected = valid[permutation[:n_target]]
        targets[b, selected] = True

    return targets
# end sample_target_bars

def replace_bars_with_mask(ids: torch.Tensor, token_mask: torch.Tensor,
                           target_bars: torch.Tensor, pad_id: int,
                           mask_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Replace each selected [B,T] row with [MASK] and return new token mask."""
    ids = ids.clone()
    token_mask = token_mask.clone()
    ids[target_bars] = pad_id
    token_mask[target_bars] = False
    ids[..., 0][target_bars] = mask_id
    token_mask[..., 0][target_bars] = True
    return ids, token_mask
# end replace_bars_with_mask

def mask_labels_for_target_bars(labels: torch.Tensor, target_bars: torch.Tensor) -> torch.Tensor:
    labels = labels.clone()
    labels[~target_bars] = -100
    return labels
# end mask_labels_for_target_bars

def prepare_stage11_batch(batch: dict, tokenizer, mask_ratio: float,
                          generator: Optional[torch.Generator] = None) -> Tuple[dict, tuple, torch.Tensor]:
    """Prepare core-only masked reconstruction batch."""
    result = dict(batch)
    target_bars = sample_target_bars(batch["bar_mask"], mask_ratio, generator)

    result["core_ids"], result["core_mask"] = replace_bars_with_mask(
        batch["core_ids"], batch["core_mask"], target_bars,
        tokenizer.core_encoder_pad_id,
        tokenizer.core_encoder_vocab["MASK_None"],
    )

    # The surface encoder receives MASK on all real bars. Its contribution is
    # also hidden through the temporal visibility mask below.
    surface_ids = torch.full_like(batch["surface_ids"], tokenizer.surface_encoder_pad_id)
    surface_mask = torch.zeros_like(batch["surface_mask"], dtype=torch.bool)
    surface_ids[..., 0][batch["bar_mask"]] = tokenizer.surface_encoder_vocab["MASK_None"]
    surface_mask[..., 0][batch["bar_mask"]] = True
    result["surface_ids"] = surface_ids
    result["surface_mask"] = surface_mask

    result["core_decoder_labels"] = mask_labels_for_target_bars(
        batch["core_decoder_labels"], target_bars
    )
    # The surface decoder is not called in this stage.
    context_masks = (batch["bar_mask"], torch.zeros_like(batch["bar_mask"]))
    return result, context_masks, target_bars
# end prepare_stage11_batch

def prepare_stage12_batch(batch: dict, tokenizer, mask_ratio: float,
                          generator: Optional[torch.Generator] = None) -> Tuple[dict, tuple, torch.Tensor]:
    """Prepare surface-only masked reconstruction conditioned on full core."""
    # result = strip_previous_bar_surface_prefix(batch, tokenizer)
    result = dict(batch)
    target_bars = sample_target_bars(batch["bar_mask"], mask_ratio, generator)

    result["surface_ids"], result["surface_mask"] = replace_bars_with_mask(
        batch["surface_ids"], batch["surface_mask"], target_bars,
        tokenizer.surface_encoder_pad_id,
        tokenizer.surface_encoder_vocab["MASK_None"],
    )

    result["surface_decoder_labels"] = mask_labels_for_target_bars(
        result["surface_decoder_labels"], target_bars
    )
    # Core remains visible at every real bar; surface MASK tokens remain
    # visible as explicit observations at target bars.
    context_masks = (batch["bar_mask"], batch["bar_mask"])
    return result, context_masks, target_bars
# end prepare_stage12_batch

# ---------------------------------------------------------------------------
# Training stage setup
# ---------------------------------------------------------------------------


def configure_stage(model: nn.Module, stage: str) -> None:
    """Set trainability for the requested stage."""
    if stage == "stage1":
        set_requires_grad(model.core_encoder, True)
        set_requires_grad(model.surface_encoder, False)
        set_requires_grad(model.temporal_encoder, True)
        set_requires_grad(model.core_decoder, True)
        set_requires_grad(model.surface_decoder, False)
    elif stage == "stage2":
        set_requires_grad(model.core_encoder, False)
        set_requires_grad(model.surface_encoder, True)
        set_requires_grad(model.temporal_encoder, True)
        set_requires_grad(model.core_decoder, False)
        set_requires_grad(model.surface_decoder, True)
    else:
        raise ValueError(f"Unknown stage: {stage}")

    set_requires_grad(model.text_projection, True)
# end configure_stage

def set_stage_train_eval_modes(model: nn.Module, stage: str) -> None:
    model.train()
    if stage == "stage1":
        model.surface_encoder.eval()
        model.surface_decoder.eval()
    else:
        model.core_encoder.eval()
# end set_stage_train_eval_modes

def build_optimizer(model: nn.Module, learning_rate: float,
                    weight_decay: float) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=learning_rate, weight_decay=weight_decay)
# end build_optimizer

def build_scheduler(optimizer, total_steps: int, warmup_steps: int):
    if total_steps <= 0:
        return None
    warmup_steps = max(0, min(warmup_steps, total_steps - 1))

    def scale(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        remaining = max(1, total_steps - warmup_steps)
        return max(0.0, float(total_steps - step) / float(remaining))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
# end build_scheduler

# ---------------------------------------------------------------------------
# Epoch execution and metrics
# ---------------------------------------------------------------------------


def count_supervised_tokens(labels: torch.Tensor) -> int:
    return int(labels.ne(-100).sum().item())
# end count_supervised_tokens

def validate_dataset_token_ids(dataset_dict, tokenizer) -> None:
    vocab_fields = (
        ("core_ids", "core_tokens", "core_encoder_vocab"),
        ("surface_ids", "surface_tokens", "surface_encoder_vocab"),
        ("core_decoder_event_ids", "core_tokens", "core_decoder_vocab"),
        ("surface_decoder_surface_ids", "surface_tokens", "surface_decoder_vocab"),
    )

    for split_name in ("train", "validation", "test"):
        split = dataset_dict[split_name]
        if len(split) == 0:
            continue

        piece = split[0]
        for bar_index, bar in enumerate(piece["bars"]):
            checks = [
                (ids_field, bar[tokens_field], getattr(tokenizer, vocab_field))
                for ids_field, tokens_field, vocab_field in vocab_fields
            ]
            checks.append((
                "surface_decoder_core_prefix_ids",
                ["Core", *bar["core_tokens"], "Surface"],
                tokenizer.surface_decoder_vocab,
            ))

            for ids_field, tokens, vocab in checks:
                try:
                    expected_ids = [vocab[token] for token in tokens]
                except KeyError as exc:
                    raise ValueError(
                        f"{split_name} dataset contains token {exc.args[0]!r} "
                        "that is not in the current tokenizer vocabulary. "
                        "Regenerate the dataset with the same tokenizer settings "
                        "used for training."
                    ) from exc

                if bar[ids_field] != expected_ids:
                    raise ValueError(
                        f"{split_name} dataset token IDs do not match the current "
                        f"tokenizer ({ids_field}, piece {piece['piece_id']!r}, "
                        f"bar {bar_index}). Regenerate the dataset with the same "
                        "tokenizer settings used for training."
                    )
# end validate_dataset_token_ids

def run_epoch(model: nn.Module, loader: DataLoader, tokenizer,
              device: torch.device, stage: str, mask_ratio: float,
              optimizer=None, scheduler=None, grad_clip: float = 1.0,
              amp: bool = False, seed: int = 0, epoch: int = 0,
              log_interval: int = 100) -> dict:
    training = optimizer is not None
    set_stage_train_eval_modes(model, stage)
    model.text_projection.train(training)

    scaler_enabled = amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)

    total_loss_weighted = 0.0
    total_tokens = 0

    total_core_loss_weighted = 0.0
    total_core_tokens = 0

    total_surface_loss_weighted = 0.0
    total_surface_tokens = 0
    
    total_batches = 0
    skipped_batches = 0
    start_time = time.time()

    for step, raw_batch in enumerate(loader):
        batch = move_batch_to_device(raw_batch, device)

        # A fresh deterministic generator per validation batch/epoch gives
        # repeatable validation corruption while still varying it by epoch.
        generator = torch.Generator(device=device)
        generator.manual_seed(seed + epoch * 100003 + step)

        if stage == "stage1":
            core_batch, core_context_masks, core_targets = (
                prepare_stage11_batch(
                    batch, tokenizer, mask_ratio, generator
                )
            )
            decode_core, decode_surface = True, False
        elif stage == "stage2":
            core_batch, core_context_masks, core_targets = (
                prepare_stage11_batch(
                    batch, tokenizer, mask_ratio, generator
                )
            )

            surface_batch, surface_context_masks, surface_targets = (
                prepare_stage12_batch(
                    batch, tokenizer, mask_ratio, generator
                )
            )
            decode_core, decode_surface = True, True

        # n_tokens = count_supervised_tokens(prepared[labels_key])
        # if n_tokens == 0:
        #     skipped_batches += 1
        #     continue

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            caption_embeddings = get_caption_embeddings(batch, device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=scaler_enabled,
            ):

                if stage == "stage1":

                    output = model(
                        caption_embeddings=caption_embeddings,
                        batch=core_batch,
                        decode_core=True,
                        decode_surface=False,
                        core_context_masks=core_context_masks,
                    )

                    core_loss = output["core_loss"]
                    surface_loss = None

                    loss = core_loss

                else:

                    # Forward pass A: Core reconstruction
                    core_output = model(
                        caption_embeddings=caption_embeddings,
                        batch=core_batch,
                        decode_core=True,
                        decode_surface=False,
                        core_context_masks=core_context_masks,
                    )

                    # Forward pass B: Surface reconstruction
                    surface_output = model(
                        caption_embeddings=caption_embeddings,
                        batch=surface_batch,
                        decode_core=False,
                        decode_surface=True,
                        surface_context_masks=surface_context_masks,
                    )

                    core_loss = core_output["core_loss"]
                    surface_loss = surface_output["surface_loss"]

                    loss = core_loss + surface_loss
                # end if stage
            # end autocast

            n_core_tokens = count_supervised_tokens(
                core_batch["core_decoder_labels"]
            )

            if stage == "stage1":
                n_surface_tokens = 0
            else:
                n_surface_tokens = count_supervised_tokens(
                    surface_batch["surface_decoder_labels"]
                )

            n_tokens = n_core_tokens + n_surface_tokens

            if training:
                if scaler_enabled:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        [p for group in optimizer.param_groups for p in group["params"]],
                        grad_clip,
                    )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        [p for group in optimizer.param_groups for p in group["params"]],
                        grad_clip,
                    )
                    optimizer.step()
                if scheduler is not None:
                    scheduler.step()

        total_loss_weighted += float(loss.detach().item()) * n_tokens
        total_tokens += n_tokens
        total_batches += 1

        # Accumulate core loss weighted by the number of supervised core tokens.
        if n_core_tokens > 0:
            total_core_loss_weighted += (
                float(core_loss.detach().item()) * n_core_tokens
            )
            total_core_tokens += n_core_tokens

        # Accumulate surface loss independently.
        if surface_loss is not None and n_surface_tokens > 0:
            total_surface_loss_weighted += (
                float(surface_loss.detach().item()) * n_surface_tokens
            )
            total_surface_tokens += n_surface_tokens

        total_batches += 1

        if training and log_interval > 0 and (step + 1) % log_interval == 0:
            mean_core_loss = (
                total_core_loss_weighted / max(1, total_core_tokens)
            )

            if total_surface_tokens > 0:
                mean_surface_loss = (
                    total_surface_loss_weighted / total_surface_tokens
                )
                mean_total_loss = mean_core_loss + mean_surface_loss

                print(
                    f"  step {step + 1}/{len(loader)}"
                    f" | core={mean_core_loss:.5f}"
                    f" | surface={mean_surface_loss:.5f}"
                    f" | total={mean_total_loss:.5f}"
                    f" | core_tokens={total_core_tokens:,}"
                    f" | surface_tokens={total_surface_tokens:,}"
                )
            else:
                print(
                    f"  step {step + 1}/{len(loader)}"
                    f" | core={mean_core_loss:.5f}"
                    f" | surface=N/A"
                    f" | total={mean_core_loss:.5f}"
                    f" | core_tokens={total_core_tokens:,}"
                )

    elapsed = time.time() - start_time
    mean_core_loss = (
        total_core_loss_weighted / max(1, total_core_tokens)
    )

    mean_surface_loss = (
        total_surface_loss_weighted / total_surface_tokens
        if total_surface_tokens > 0
        else None
    )

    # Stage 1 optimizes core reconstruction only.
    # Stage 2 optimizes the sum of core and surface reconstruction losses.
    if mean_surface_loss is not None:
        mean_total_loss = mean_core_loss + mean_surface_loss
    else:
        mean_total_loss = mean_core_loss

    return {
        "loss": mean_total_loss,
        "core_loss": mean_core_loss,
        "surface_loss": mean_surface_loss,
        "tokens": total_core_tokens + total_surface_tokens,
        "core_tokens": total_core_tokens,
        "surface_tokens": total_surface_tokens,
        "batches": total_batches,
        "skipped_batches": skipped_batches,
        "seconds": elapsed,
    }
# end run_epoch

# ---------------------------------------------------------------------------
# Checkpointing and logs
# ---------------------------------------------------------------------------


def save_checkpoint(path: Path, model: nn.Module, optimizer, scheduler,
                    stage: str, epoch: int,
                    global_epoch: int, best_val: float, args, tokenizer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "stage": stage,
        "epoch": epoch,
        "global_epoch": global_epoch,
        "best_val": best_val,
        "args": vars(args),
        "tokenizer_vocabs": {
            "core_encoder_vocab": tokenizer.core_encoder_vocab,
            "surface_encoder_vocab": tokenizer.surface_encoder_vocab,
            "core_decoder_vocab": tokenizer.core_decoder_vocab,
            "surface_decoder_vocab": tokenizer.surface_decoder_vocab,
        },
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }
    torch.save(payload, path)
# end save_checkpoint

def load_checkpoint(path: Path, model: nn.Module, device: torch.device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    rng = checkpoint.get("rng_state")
    if rng:
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])

        def cpu_rng_state(state, name: str) -> torch.Tensor:
            if not isinstance(state, torch.Tensor) or state.dtype != torch.uint8:
                state_type = type(state).__name__
                state_dtype = getattr(state, "dtype", None)
                raise TypeError(
                    f"Checkpoint {name} RNG state must be a torch.uint8 tensor; "
                    f"got {state_type} with dtype {state_dtype}"
                )
            return state.detach().to(device="cpu").contiguous()

        torch.set_rng_state(cpu_rng_state(rng["torch"], "CPU"))
        cuda_rng_states = rng.get("cuda")
        if torch.cuda.is_available() and cuda_rng_states is not None:
            torch.cuda.set_rng_state_all([
                cpu_rng_state(state, f"CUDA device {index}")
                for index, state in enumerate(cuda_rng_states)
            ])
    return checkpoint
# end load_checkpoint

def append_metrics(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    fields = [
        "global_epoch",
        "stage",
        "stage_epoch",

        "train_loss",
        "train_core_loss",
        "train_surface_loss",

        "val_loss",
        "val_core_loss",
        "val_surface_loss",

        "train_tokens",
        "train_core_tokens",
        "train_surface_tokens",

        "val_tokens",
        "val_core_tokens",
        "val_surface_tokens",

        "train_seconds",
        "val_seconds",
        "learning_rate",
    ]
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fields})
# end append_metrics

def write_jsonl(path: Path, record: dict) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(record, default=str) + "\n")
# end write_jsonl

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-path", required=True, help="DatasetDict directory created by save_to_disk()")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume", default=None, help="Checkpoint path to resume from")

    parser.add_argument("--stage1-epochs", type=int, default=30)
    parser.add_argument("--stage2-epochs", type=int, default=30)
    parser.add_argument("--stage1-batch-size", type=int, default=16)
    parser.add_argument("--stage2-batch-size", type=int, default=4)
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-caption-length", type=int, default=512,
                        help="Retained for compatibility with the collator; cached embeddings are used")

    parser.add_argument("--use_surface_previous", type=float, default=0.0)
    parser.add_argument("--use_surface_next", type=float, default=0.0)
    parser.add_argument("--use_surface_try_to_include", type=float, default=0.0)

    parser.add_argument("--mask-ratio", type=float, default=0.25)
    parser.add_argument("--stage1-lr", type=float, default=2e-4)
    parser.add_argument("--stage2-lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--grad-clip", type=float, default=1.0)

    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--max-bars", type=int, default=16)
    parser.add_argument("--core-encoder-max-length", type=int, default=128)
    parser.add_argument("--surface-encoder-max-length", type=int, default=2048)
    parser.add_argument("--core-decoder-max-length", type=int, default=256)
    parser.add_argument("--surface-decoder-max-length", type=int, default=4096)
    parser.add_argument("--encoder-layers", type=int, default=3)
    parser.add_argument("--temporal-layers", type=int, default=4)
    parser.add_argument("--decoder-layers", type=int, default=3)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--ff-dim", type=int, default=2048)
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--save-every-epoch", action="store_true", default=True)
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA mixed precision")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--beat-res", type=int, default=12)
    parser.add_argument("--no-chord-symbols", action="store_true")
    return parser.parse_args()
# end parse_args

def main():
    args = parse_args()
    if args.stage1_epochs < 0 or args.stage2_epochs < 0 or (args.stage1_epochs + args.stage2_epochs) == 0:
        raise ValueError("At least one training epoch must be requested")

    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    amp = not args.no_amp and device.type == "cuda"

    print("Loading tokenizer and dataset...")
    tokenizer = build_remi_plus_tokenizer(
        beat_res=args.beat_res,
        use_chord_symbols=not args.no_chord_symbols,
    )
    dataset_dict = load_from_disk(args.dataset_path)
    required_splits = {"train", "validation", "test"}
    missing_splits = required_splits - set(dataset_dict.keys())
    if missing_splits:
        raise ValueError(f"DatasetDict is missing required splits: {sorted(missing_splits)}")

    validate_dataset_token_ids(dataset_dict, tokenizer)

    for split in required_splits:
        if "caption_embedding" not in dataset_dict[split].column_names:
            raise ValueError(
                f"Dataset split {split!r} is missing the 'caption_embedding' column"
            )
    if len(dataset_dict["train"]) == 0:
        raise ValueError("The training split must contain at least one piece")

    sample_embedding = torch.as_tensor(
        dataset_dict["train"][0]["caption_embedding"],
        dtype=torch.float32,
    )
    if sample_embedding.ndim != 1 or sample_embedding.numel() == 0:
        raise ValueError(
            "Each caption_embedding must be a non-empty one-dimensional vector; "
            f"got shape {tuple(sample_embedding.shape)}"
        )
    text_dim = sample_embedding.numel()
    print(f"Using cached caption embeddings from dataset | dimension: {text_dim}")

    model = build_coresurf_model(
        tokenizer,
        text_embedding_dim=text_dim,
        d_model=args.d_model,
        max_bars=args.max_bars,
        core_encoder_max_length=args.core_encoder_max_length,
        surface_encoder_max_length=args.surface_encoder_max_length,
        core_decoder_max_length=args.core_decoder_max_length,
        surface_decoder_max_length=args.surface_decoder_max_length,
        encoder_layers=args.encoder_layers,
        temporal_layers=args.temporal_layers,
        decoder_layers=args.decoder_layers,
        n_heads=args.n_heads,
        ff_dim=args.ff_dim,
        dropout=args.dropout,
    ).to(device)

    start_stage = "stage1"
    start_epoch = 0
    global_epoch = 0
    resume_checkpoint = None
    if args.resume:
        print(f"Loading checkpoint: {args.resume}")
        resume_checkpoint = load_checkpoint(Path(args.resume), model, device)
        saved_vocabs = resume_checkpoint.get("tokenizer_vocabs", {})
        for vocab_name in ("core_encoder_vocab", "surface_encoder_vocab",
                           "core_decoder_vocab", "surface_decoder_vocab"):
            if vocab_name in saved_vocabs and saved_vocabs[vocab_name] != getattr(tokenizer, vocab_name):
                raise ValueError(
                    f"Tokenizer vocabulary mismatch for {vocab_name}. "
                    "Recreate the tokenizer with the same MidiTok version and settings used for this checkpoint."
                )
        start_stage = resume_checkpoint["stage"]
        start_epoch = int(resume_checkpoint["epoch"]) + 1
        global_epoch = int(resume_checkpoint.get("global_epoch", 0))
        print(f"  resuming at {start_stage}, epoch {start_epoch + 1}")

    history_path = output_dir / "metrics.csv"
    jsonl_path = output_dir / "metrics.jsonl"
    last_path = output_dir / "last.pt"

    stages = [
        ("stage1", args.stage1_epochs, args.stage1_lr, args.stage1_batch_size),
        ("stage2", args.stage2_epochs, args.stage2_lr, args.stage2_batch_size),
    ]
    resume_reached = args.resume is None

    for stage, epochs, lr, batch_size in stages:
        if not resume_reached:
            if stage != start_stage:
                continue
            resume_reached = True
        if epochs == 0:
            continue

        stage_best_path = output_dir / f"best_{stage}.pt"
        best_checkpoint_path = None
        best_val = math.inf
        resuming_this_stage = (
            resume_checkpoint is not None and stage == start_stage
        )
        if resuming_this_stage:
            best_val = float(resume_checkpoint.get("best_val", math.inf))
            resume_best_path = (
                Path(args.resume).expanduser().resolve().parent
                / f"best_{stage}.pt"
            )
            if resume_best_path.is_file():
                if resume_best_path.resolve() != stage_best_path.resolve():
                    shutil.copy2(resume_best_path, stage_best_path)
                best_checkpoint_path = stage_best_path

        loaders = make_coresurf_dataloaders(
            dataset_dict=dataset_dict,
            tokenizer=tokenizer,
            text_tokenizer=None,
            batch_size=batch_size,
            sequence_length=args.sequence_length,
            stride=args.stride,
            num_workers=args.num_workers,
            max_caption_length=args.max_caption_length,
            use_surface_previous=args.use_surface_previous,
            use_surface_next=args.use_surface_next,
            use_surface_try_to_include=args.use_surface_try_to_include
        )

        configure_stage(model, stage)
        optimizer = build_optimizer(model, lr, args.weight_decay)
        steps_per_epoch = len(loaders["train"])
        # Keep the original stage schedule length when resuming so the saved
        # scheduler state continues on the same learning-rate trajectory.
        total_steps = max(1, epochs * steps_per_epoch)
        scheduler = build_scheduler(optimizer, total_steps, args.warmup_steps)

        stage_start_epoch = start_epoch if resuming_this_stage else 0
        if resuming_this_stage:
            if resume_checkpoint.get("optimizer") is not None:
                optimizer.load_state_dict(resume_checkpoint["optimizer"])
            if scheduler is not None and resume_checkpoint.get("scheduler") is not None:
                try:
                    scheduler.load_state_dict(resume_checkpoint["scheduler"])
                except Exception as exc:
                    print(f"Warning: scheduler state not restored ({exc})")
            best_val = float(resume_checkpoint.get("best_val", math.inf))

        print("\n" + "=" * 78)
        print(f"{stage.upper()} | epochs={epochs} | trainable parameters="
              f"{count_trainable_parameters(model):,}")
        print("=" * 78)

        for stage_epoch in range(stage_start_epoch, epochs):
            global_epoch += 1
            print(f"\n{stage} epoch {stage_epoch + 1}/{epochs} (global {global_epoch})")

            train_metrics = run_epoch(
                model, loaders["train"], tokenizer,
                device, stage, args.mask_ratio, optimizer=optimizer,
                scheduler=scheduler, grad_clip=args.grad_clip, amp=amp,
                seed=args.seed + 17, epoch=stage_epoch,
                log_interval=args.log_interval,
            )
            val_metrics = run_epoch(
                model, loaders["validation"], tokenizer,
                device, stage, args.mask_ratio, optimizer=None, scheduler=None,
                grad_clip=args.grad_clip, amp=amp,
                seed=args.seed + 1000003, epoch=stage_epoch,
                log_interval=0,
            )

            current_lr = optimizer.param_groups[0]["lr"]
            row = {
                "global_epoch": global_epoch,
                "stage": stage,
                "stage_epoch": stage_epoch + 1,

                "train_loss": train_metrics["loss"],
                "train_core_loss": train_metrics["core_loss"],
                "train_surface_loss": train_metrics["surface_loss"],

                "val_loss": val_metrics["loss"],
                "val_core_loss": val_metrics["core_loss"],
                "val_surface_loss": val_metrics["surface_loss"],

                "train_tokens": train_metrics["tokens"],
                "train_core_tokens": train_metrics["core_tokens"],
                "train_surface_tokens": train_metrics["surface_tokens"],

                "val_tokens": val_metrics["tokens"],
                "val_core_tokens": val_metrics["core_tokens"],
                "val_surface_tokens": val_metrics["surface_tokens"],

                "train_seconds": round(train_metrics["seconds"], 2),
                "val_seconds": round(val_metrics["seconds"], 2),
                "learning_rate": current_lr,
            }
            append_metrics(history_path, row)
            write_jsonl(jsonl_path, {**row, "train": train_metrics, "validation": val_metrics})

            def format_surface_loss(metrics):
                if metrics["surface_loss"] is None:
                    return "N/A"
                return f"{metrics['surface_loss']:.5f}"


            print(
                f"  train | "
                f"core: {train_metrics['core_loss']:.5f} | "
                f"surface: {format_surface_loss(train_metrics)} | "
                f"total: {train_metrics['loss']:.5f}"
            )

            print(
                f"  valid | "
                f"core: {val_metrics['core_loss']:.5f} | "
                f"surface: {format_surface_loss(val_metrics)} | "
                f"total: {val_metrics['loss']:.5f}"
            )

            print(
                f"  target tokens | "
                f"train core: {train_metrics['core_tokens']:,}, "
                f"surface: {train_metrics['surface_tokens']:,} | "
                f"valid core: {val_metrics['core_tokens']:,}, "
                f"surface: {val_metrics['surface_tokens']:,}"
            )

            if val_metrics["loss"] < best_val:
                best_val = val_metrics["loss"]
                save_checkpoint(stage_best_path, model, optimizer, scheduler,
                                stage, stage_epoch, global_epoch, best_val, args, tokenizer)
                best_checkpoint_path = stage_best_path
                print(f"  saved new best checkpoint: {stage_best_path}")

            save_checkpoint(last_path, model, optimizer, scheduler,
                            stage, stage_epoch, global_epoch, best_val, args, tokenizer)

        # When moving from Stage 1.1 to 1.2, keep the learned model weights,
        # but create a fresh optimizer/scheduler with the Stage 1.2 trainable set.
        start_epoch = 0
        resume_checkpoint = None
        if best_checkpoint_path is None:
            raise RuntimeError(
                f"No best checkpoint is available for {stage}. "
                f"Expected a validation improvement or an existing checkpoint at "
                f"{stage_best_path}."
            )
        print(f"  loading best checkpoint: {best_checkpoint_path}")
        load_checkpoint(best_checkpoint_path, model, device)

    # Save a final model-only convenience checkpoint as well as last.pt.
    torch.save({
        "model": model.state_dict(),
        "d_model": args.d_model,
        "text_embedding_dim": text_dim,
        "tokenizer_vocabs": {
            "core_encoder_vocab": tokenizer.core_encoder_vocab,
            "surface_encoder_vocab": tokenizer.surface_encoder_vocab,
            "core_decoder_vocab": tokenizer.core_decoder_vocab,
            "surface_decoder_vocab": tokenizer.surface_decoder_vocab,
        },
        "args": vars(args),
    }, output_dir / "final_model.pt")

    print("\nTraining finished.")
    print(f"Checkpoints and logs: {output_dir.resolve()}")
    print("  last.pt, best_stage1.pt, best_stage2.pt, final_model.pt, metrics.csv, metrics.jsonl")


if __name__ == "__main__":
    main()
