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

Caption embeddings are precomputed and stored as a torch file. Supported
formats are documented in --help and load_caption_embeddings().

Example:
  python train_coresurf.py \
      --dataset-path ./encoded_dataset \
      --caption-embeddings ./caption_embeddings.pt \
      --output-dir ./runs/coresurf_v1 \
      --stage1-epochs 30 --stage2-epochs 30 --batch-size 8

The dataset path must be a Hugging Face DatasetDict saved with save_to_disk()
and contain train, validation, and test splits. Each piece must contain
piece_id, caption, num_bars, and bars, with each bar already processed by
REMIPlusTokenizer.encode_bar().
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from datasets import load_from_disk

from tokenizer import build_remi_plus_tokenizer
from datasetUtils import make_coresurf_dataloaders
from coresurf_models import build_coresurf_model


# ---------------------------------------------------------------------------
# Reproducibility and small utilities
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def count_trainable_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def set_requires_grad(module: nn.Module, enabled: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = enabled


def move_batch_to_device(batch: dict, device: torch.device) -> dict:
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device, non_blocking=True) if torch.is_tensor(value) else value
    return moved


# ---------------------------------------------------------------------------
# Cached caption embeddings
# ---------------------------------------------------------------------------


def load_caption_embeddings(path: str) -> Tuple[Dict[str, torch.Tensor], int]:
    """Load a piece_id -> embedding mapping.

    Accepted torch-save formats:
      1. {piece_id: tensor[D], ...}
      2. {"embeddings": {piece_id: tensor[D], ...}}
      3. {"piece_ids": [...], "embeddings": tensor[N,D]}

    The resulting embeddings are detached CPU float32 tensors. The embedding
    dimension is inferred from the first item.
    """
    payload = torch.load(path, map_location="cpu", weights_only=False)

    if isinstance(payload, dict) and "embeddings" in payload:
        raw = payload["embeddings"]
        if isinstance(raw, dict):
            mapping = raw
        elif isinstance(raw, torch.Tensor) and "piece_ids" in payload:
            ids = payload["piece_ids"]
            if len(ids) != raw.shape[0]:
                raise ValueError("piece_ids and embeddings have different lengths")
            mapping = dict(zip(ids, raw))
        else:
            raise ValueError("Unsupported 'embeddings' payload format")
    elif isinstance(payload, dict):
        mapping = payload
    else:
        raise ValueError("Caption embedding file must contain a dictionary")

    result: Dict[str, torch.Tensor] = {}
    for key, value in mapping.items():
        if not torch.is_tensor(value):
            value = torch.as_tensor(value)
        value = value.detach().to(dtype=torch.float32, device="cpu").flatten()
        result[str(key)] = value

    if not result:
        raise ValueError("No caption embeddings found")

    dimensions = {int(v.numel()) for v in result.values()}
    if len(dimensions) != 1:
        raise ValueError(f"Caption embeddings have inconsistent dimensions: {dimensions}")

    return result, dimensions.pop()


class TextProjection(nn.Module):
    """Project a frozen cached text embedding into CoreSurf's d_model space."""

    def __init__(self, input_dim: int, output_dim: int = 512):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(x)


def get_text_latents(batch: dict, embeddings: Dict[str, torch.Tensor], projection: nn.Module,
                     device: torch.device) -> torch.Tensor:
    vectors = []
    for piece_id in batch["piece_ids"]:
        key = str(piece_id)
        if key not in embeddings:
            raise KeyError(
                f"No cached caption embedding for piece_id={piece_id!r}. "
                "Check that the embedding file uses the dataset's piece_id values."
            )
        vectors.append(embeddings[key])
    raw = torch.stack(vectors, dim=0).to(device, non_blocking=True)
    return projection(raw)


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


def mask_labels_for_target_bars(labels: torch.Tensor, target_bars: torch.Tensor) -> torch.Tensor:
    labels = labels.clone()
    labels[~target_bars] = -100
    return labels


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


def strip_previous_bar_surface_prefix(batch: dict, tokenizer) -> dict:
    """Remove Previous_Bar and prior surface tokens from decoder prompts.

    datasetUtils currently builds:
      Previous_Bar + previous_surface + Core + current_core + Surface + target

    This function keeps:
      Core + current_core + Surface + target

    It reconstructs padding and labels using the shifted sequence contract in
    datasetUtils.make_decoder_sequences().
    """
    result = dict(batch)
    input_ids = batch["surface_decoder_input_ids"]
    attention = batch["surface_decoder_attention_mask"].bool()
    labels = batch["surface_decoder_labels"]

    core_id = tokenizer.surface_decoder_vocab["Core"]
    pad_id = tokenizer.surface_decoder_pad_id

    rows = []
    label_rows = []
    batch_size, num_bars, _ = input_ids.shape

    for b in range(batch_size):
        piece_inputs = []
        piece_labels = []
        for t in range(num_bars):
            valid_len = int(attention[b, t].sum().item())
            if valid_len == 0:
                piece_inputs.append([])
                piece_labels.append([])
                continue

            ids = input_ids[b, t, :valid_len]
            labs = labels[b, t, :valid_len]
            core_positions = torch.nonzero(ids.eq(core_id), as_tuple=False).flatten()
            if core_positions.numel() == 0:
                raise ValueError("Could not find 'Core' marker in surface decoder prompt")
            core_pos = int(core_positions[0].item())

            target_positions = torch.nonzero(labs.ne(-100), as_tuple=False).flatten()
            if target_positions.numel() == 0:
                raise ValueError("Surface decoder sequence has no target labels")
            first_target_pos = int(target_positions[0].item())
            if core_pos > first_target_pos:
                raise ValueError("Malformed surface sequence: Core marker occurs after target start")

            new_ids = ids[core_pos:].tolist()
            new_labels = ([-100] * (first_target_pos - core_pos)
                          + labs[first_target_pos:].tolist())
            if len(new_ids) != len(new_labels):
                raise RuntimeError("Surface decoder input/label lengths diverged while stripping prefix")
            piece_inputs.append(new_ids)
            piece_labels.append(new_labels)

        rows.append(piece_inputs)
        label_rows.append(piece_labels)

    max_len = max(1, max((len(seq) for row in rows for seq in row), default=0))
    new_input = torch.full((batch_size, num_bars, max_len), pad_id,
                           dtype=input_ids.dtype, device=input_ids.device)
    new_attention = torch.zeros((batch_size, num_bars, max_len),
                                dtype=torch.bool, device=input_ids.device)
    new_labels = torch.full((batch_size, num_bars, max_len), -100,
                            dtype=labels.dtype, device=labels.device)

    for b in range(batch_size):
        for t in range(num_bars):
            seq = rows[b][t]
            lab = label_rows[b][t]
            if not seq:
                continue
            n = len(seq)
            new_input[b, t, :n] = torch.as_tensor(seq, dtype=input_ids.dtype, device=input_ids.device)
            new_attention[b, t, :n] = True
            new_labels[b, t, :n] = torch.as_tensor(lab, dtype=labels.dtype, device=labels.device)

    result["surface_decoder_input_ids"] = new_input
    result["surface_decoder_attention_mask"] = new_attention
    result["surface_decoder_labels"] = new_labels
    return result


def prepare_stage12_batch(batch: dict, tokenizer, mask_ratio: float,
                          generator: Optional[torch.Generator] = None) -> Tuple[dict, tuple, torch.Tensor]:
    """Prepare surface-only masked reconstruction conditioned on full core."""
    result = strip_previous_bar_surface_prefix(batch, tokenizer)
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


# ---------------------------------------------------------------------------
# Training stage setup
# ---------------------------------------------------------------------------


def configure_stage(model: nn.Module, text_projection: nn.Module, stage: str) -> None:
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

    set_requires_grad(text_projection, True)


def set_stage_train_eval_modes(model: nn.Module, stage: str) -> None:
    model.train()
    if stage == "stage1":
        model.surface_encoder.eval()
        model.surface_decoder.eval()
    else:
        model.core_encoder.eval()
        model.core_decoder.eval()


def build_optimizer(model: nn.Module, text_projection: nn.Module,
                    learning_rate: float, weight_decay: float) -> torch.optim.Optimizer:
    params = [p for p in list(model.parameters()) + list(text_projection.parameters())
              if p.requires_grad]
    return torch.optim.AdamW(params, lr=learning_rate, weight_decay=weight_decay)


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


# ---------------------------------------------------------------------------
# Epoch execution and metrics
# ---------------------------------------------------------------------------


def count_supervised_tokens(labels: torch.Tensor) -> int:
    return int(labels.ne(-100).sum().item())


def run_epoch(model: nn.Module, text_projection: nn.Module,
              loader: DataLoader, embeddings: Dict[str, torch.Tensor], tokenizer,
              device: torch.device, stage: str, mask_ratio: float,
              optimizer=None, scheduler=None, grad_clip: float = 1.0,
              amp: bool = False, seed: int = 0, epoch: int = 0,
              log_interval: int = 100) -> dict:
    training = optimizer is not None
    set_stage_train_eval_modes(model, stage)
    text_projection.train(training)

    scaler_enabled = amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)

    total_loss_weighted = 0.0
    total_tokens = 0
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
            prepared, context_masks, target_bars = prepare_stage11_batch(
                batch, tokenizer, mask_ratio, generator
            )
            labels_key = "core_decoder_labels"
            decode_core, decode_surface = True, False
        else:
            prepared, context_masks, target_bars = prepare_stage12_batch(
                batch, tokenizer, mask_ratio, generator
            )
            labels_key = "surface_decoder_labels"
            decode_core, decode_surface = False, True

        n_tokens = count_supervised_tokens(prepared[labels_key])
        if n_tokens == 0:
            skipped_batches += 1
            continue

        text_latents = get_text_latents(batch, embeddings, text_projection, device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=scaler_enabled):
                output = model(
                    text_latents=text_latents,
                    batch=prepared,
                    decode_core=decode_core,
                    decode_surface=decode_surface,
                    core_context_masks=context_masks if stage == "stage1" else None,
                    surface_context_masks=context_masks if stage == "stage2" else None,
                )
                loss_key = "core_loss" if stage == "stage1" else "surface_loss"
                loss = output[loss_key]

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

        if training and log_interval > 0 and (step + 1) % log_interval == 0:
            mean_loss = total_loss_weighted / max(1, total_tokens)
            print(f"  step {step + 1}/{len(loader)} | token-loss={mean_loss:.5f} | tokens={total_tokens}")

    elapsed = time.time() - start_time
    return {
        "loss": total_loss_weighted / max(1, total_tokens),
        "tokens": total_tokens,
        "batches": total_batches,
        "skipped_batches": skipped_batches,
        "seconds": elapsed,
    }


# ---------------------------------------------------------------------------
# Checkpointing and logs
# ---------------------------------------------------------------------------


def save_checkpoint(path: Path, model: nn.Module, text_projection: nn.Module,
                    optimizer, scheduler, stage: str, epoch: int,
                    global_epoch: int, best_val: float, args, tokenizer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "text_projection": text_projection.state_dict(),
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


def load_checkpoint(path: Path, model: nn.Module, text_projection: nn.Module,
                    device: torch.device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    text_projection.load_state_dict(checkpoint["text_projection"])
    rng = checkpoint.get("rng_state")
    if rng:
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"].cpu())
        if torch.cuda.is_available() and rng.get("cuda") is not None:
            torch.cuda.set_rng_state_all(rng["cuda"])
    return checkpoint


def append_metrics(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    fields = ["global_epoch", "stage", "stage_epoch", "train_loss", "val_loss",
              "train_tokens", "val_tokens", "train_seconds", "val_seconds",
              "learning_rate"]
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fields})


def write_jsonl(path: Path, record: dict) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(record, default=str) + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-path", required=True, help="DatasetDict directory created by save_to_disk()")
    parser.add_argument("--caption-embeddings", required=True,
                        help="torch.save file mapping piece_id to caption embedding")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume", default=None, help="Checkpoint path to resume from")

    parser.add_argument("--stage1-epochs", type=int, default=30)
    parser.add_argument("--stage2-epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-caption-length", type=int, default=128,
                        help="Retained for compatibility with the collator; cached embeddings are used")

    parser.add_argument("--mask-ratio", type=float, default=0.25)
    parser.add_argument("--stage1-lr", type=float, default=2e-4)
    parser.add_argument("--stage2-lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--grad-clip", type=float, default=1.0)

    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--max-bars", type=int, default=768)
    parser.add_argument("--core-encoder-max-length", type=int, default=64)
    parser.add_argument("--surface-encoder-max-length", type=int, default=512)
    parser.add_argument("--core-decoder-max-length", type=int, default=128)
    parser.add_argument("--surface-decoder-max-length", type=int, default=1024)
    parser.add_argument("--encoder-layers", type=int, default=4)
    parser.add_argument("--temporal-layers", type=int, default=8)
    parser.add_argument("--decoder-layers", type=int, default=6)
    parser.add_argument("--n-heads", type=int, default=8)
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

    loaders = make_coresurf_dataloaders(
        dataset_dict=dataset_dict,
        tokenizer=tokenizer,
        text_tokenizer=None,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        stride=args.stride,
        num_workers=args.num_workers,
        max_caption_length=args.max_caption_length,
    )

    print("Loading cached caption embeddings...")
    embeddings, text_dim = load_caption_embeddings(args.caption_embeddings)
    print(f"  cached embeddings: {len(embeddings):,} | dimension: {text_dim}")

    model = build_coresurf_model(
        tokenizer,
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
    text_projection = TextProjection(text_dim, args.d_model).to(device)

    # Ensure tokenizers, model, and cached embeddings agree on the global
    # piece IDs before starting expensive training.
    first_piece_ids = set(str(x) for x in dataset_dict["train"]["piece_id"][:min(10, len(dataset_dict["train"]))])
    missing_embeddings = first_piece_ids - set(embeddings)
    if missing_embeddings:
        raise KeyError(f"Caption embedding file is missing dataset piece IDs, e.g. {sorted(missing_embeddings)[:5]}")

    start_stage = "stage1"
    start_epoch = 0
    global_epoch = 0
    resume_checkpoint = None
    if args.resume:
        print(f"Loading checkpoint: {args.resume}")
        resume_checkpoint = load_checkpoint(Path(args.resume), model, text_projection, device)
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
        ("stage1", args.stage1_epochs, args.stage1_lr),
        ("stage2", args.stage2_epochs, args.stage2_lr),
    ]
    resume_reached = args.resume is None

    for stage, epochs, lr in stages:
        if epochs == 0:
            continue
        if not resume_reached:
            if stage != start_stage:
                continue
            resume_reached = True

        configure_stage(model, text_projection, stage)
        optimizer = build_optimizer(model, text_projection, lr, args.weight_decay)
        steps_per_epoch = len(loaders["train"])
        # Keep the original stage schedule length when resuming so the saved
        # scheduler state continues on the same learning-rate trajectory.
        total_steps = max(1, epochs * steps_per_epoch)
        scheduler = build_scheduler(optimizer, total_steps, args.warmup_steps)

        stage_start_epoch = start_epoch if (args.resume and stage == start_stage) else 0
        best_val = math.inf
        if resume_checkpoint is not None and stage == start_stage:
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
              f"{count_trainable_parameters(model) + count_trainable_parameters(text_projection):,}")
        print("=" * 78)

        for stage_epoch in range(stage_start_epoch, epochs):
            global_epoch += 1
            print(f"\n{stage} epoch {stage_epoch + 1}/{epochs} (global {global_epoch})")

            train_metrics = run_epoch(
                model, text_projection, loaders["train"], embeddings, tokenizer,
                device, stage, args.mask_ratio, optimizer=optimizer,
                scheduler=scheduler, grad_clip=args.grad_clip, amp=amp,
                seed=args.seed + 17, epoch=stage_epoch,
                log_interval=args.log_interval,
            )
            val_metrics = run_epoch(
                model, text_projection, loaders["validation"], embeddings, tokenizer,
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
                "val_loss": val_metrics["loss"],
                "train_tokens": train_metrics["tokens"],
                "val_tokens": val_metrics["tokens"],
                "train_seconds": round(train_metrics["seconds"], 2),
                "val_seconds": round(val_metrics["seconds"], 2),
                "learning_rate": current_lr,
            }
            append_metrics(history_path, row)
            write_jsonl(jsonl_path, {**row, "train": train_metrics, "validation": val_metrics})

            print(f"  train loss: {train_metrics['loss']:.5f} "
                  f"({train_metrics['tokens']:,} target tokens)")
            print(f"  valid loss: {val_metrics['loss']:.5f} "
                  f"({val_metrics['tokens']:,} target tokens)")

            if val_metrics["loss"] < best_val:
                best_val = val_metrics["loss"]
                best_path = output_dir / f"best_{stage}.pt"
                save_checkpoint(best_path, model, text_projection, optimizer, scheduler,
                                stage, stage_epoch, global_epoch, best_val, args, tokenizer)
                print(f"  saved new best checkpoint: {best_path}")

            save_checkpoint(last_path, model, text_projection, optimizer, scheduler,
                            stage, stage_epoch, global_epoch, best_val, args, tokenizer)

        # When moving from Stage 1.1 to 1.2, keep the learned model weights,
        # but create a fresh optimizer/scheduler with the Stage 1.2 trainable set.
        start_epoch = 0
        resume_checkpoint = None

    # Save a final model-only convenience checkpoint as well as last.pt.
    torch.save({
        "model": model.state_dict(),
        "text_projection": text_projection.state_dict(),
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
