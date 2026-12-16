#!/usr/bin/env python3
"""Five-stage training for the CoreSurf hierarchical symbolic-music model.

Stages 1-2 establish core reconstruction and surface realization. Stages 3-5
fine-tune with neighbouring-bar context, within-bar surface inpainting, and
surface-to-core inference respectively.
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

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datasets import load_from_disk

from utils.tokenizer import build_remi_plus_tokenizer
from utils.datasetUtils import make_coresurf_dataloaders, make_decoder_sequences
from models.coresurf_models import build_coresurf_model

STAGES = ("stage1", "stage2", "stage3", "stage4", "stage5")


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_requires_grad(module, enabled):
    for p in module.parameters():
        p.requires_grad = enabled


def count_trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def move_batch_to_device(batch, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in batch.items()}


def configure_stage(model, stage):
    """Set stage-specific trainability; frozen modules also run in eval mode."""
    if stage == "stage1":
        train = {"core_encoder", "temporal_encoder", "core_decoder"}
    elif stage in ("stage2", "stage3", "stage4"):
        train = {"surface_encoder", "temporal_encoder", "surface_decoder", "core_decoder"}
    elif stage == "stage5":
        # The surface representation was established in Stages 2-4. Keep both
        # component encoders fixed and adapt temporal fusion + core generation.
        train = {"temporal_encoder", "core_decoder"}
    else:
        raise ValueError(f"Unknown stage {stage}")
    for name in ("core_encoder", "surface_encoder", "temporal_encoder",
                 "core_decoder", "surface_decoder"):
        set_requires_grad(getattr(model, name), name in train)
    set_requires_grad(model.text_projection, True)


def set_stage_train_eval_modes(model, stage):
    """Enable training mode globally, but disable stochastic dropout in frozen modules.

    Keep frozen Transformer containers in training mode. In the supplied
    CoreSurf implementation, switching a frozen ComponentEncoder wholesale to
    eval mode can select a different PyTorch Transformer execution path when
    additive attention/padding masks are used. Disabling only dropout and
    MultiheadAttention dropout preserves deterministic frozen features without
    switching that execution path.
    """
    model.train()
    for name in ("core_encoder", "surface_encoder", "temporal_encoder",
                 "core_decoder", "surface_decoder", "text_projection"):
        module = getattr(model, name)
        if not any(p.requires_grad for p in module.parameters()):
            for submodule in module.modules():
                if isinstance(submodule, (nn.Dropout, nn.MultiheadAttention)):
                    submodule.eval()


def sample_target_bars(bar_mask, ratio, generator=None):
    if not (0.0 < ratio < 1.0):
        raise ValueError("bar mask ratio must be strictly between 0 and 1")
    targets = torch.zeros_like(bar_mask, dtype=torch.bool)
    for b in range(bar_mask.size(0)):
        valid = torch.nonzero(bar_mask[b], as_tuple=False).flatten()
        n = valid.numel()
        if n == 0:
            continue
        n_target = max(1, int(round(n * ratio)))
        if n > 1:
            n_target = min(n_target, n - 1)
        permutation = torch.randperm(n, generator=generator, device=valid.device)
        targets[b, valid[permutation[:n_target]]] = True
    return targets


def replace_bars_with_mask(ids, token_mask, target_bars, pad_id, mask_id):
    ids, token_mask = ids.clone(), token_mask.clone()
    ids[target_bars] = pad_id
    token_mask[target_bars] = False
    ids[..., 0][target_bars] = mask_id
    token_mask[..., 0][target_bars] = True
    return ids, token_mask


def mask_labels_for_target_bars(labels, target_bars):
    labels = labels.clone()
    labels[~target_bars] = -100
    return labels


def pad_decoder_sequences(inputs, labels, pad_id):
    """Pad nested [B][T][L] shifted decoder sequences."""
    bsz = len(inputs)
    bars = max(len(x) for x in inputs)
    length = max(1, max((len(s) for x in inputs for s in x), default=0))
    ids = torch.full((bsz, bars, length), pad_id, dtype=torch.long)
    attn = torch.zeros((bsz, bars, length), dtype=torch.bool)
    labs = torch.full((bsz, bars, length), -100, dtype=torch.long)
    for b, row in enumerate(inputs):
        for t, seq in enumerate(row):
            if seq:
                ids[b, t, :len(seq)] = torch.as_tensor(seq, dtype=torch.long)
                attn[b, t, :len(seq)] = True
                labs[b, t, :len(labels[b][t])] = torch.as_tensor(labels[b][t], dtype=torch.long)
    return ids, attn, labs


def build_surface_decoder_batch(batch, tokenizer, stage, target_bars, survivors=None):
    """Build stage-specific surface decoder prompts and target labels.

    Prefix order is Previous_Bar, previous events, Next_Bar, next events,
    optional Try_To_Include + surviving events, then Core ... Surface.
    """
    prev_marker = tokenizer.surface_decoder_vocab["Previous_Bar"]
    next_marker = tokenizer.surface_decoder_vocab["Next_Bar"]
    try_marker = tokenizer.surface_decoder_vocab["Try_To_Include"]
    core_prefixes = batch["surface_core_prefix_ids"]
    targets = batch["surface_target_ids"]
    previous = batch["previous_surface_ids"]
    following = batch["next_surface_ids"]
    inputs, labels = [], []

    for b in range(target_bars.size(0)):
        row_inputs, row_labels = [], []
        for t in range(target_bars.size(1)):
            if not bool(batch["bar_mask"][b, t]):
                row_inputs.append([tokenizer.surface_decoder_pad_id])
                row_labels.append([-100])
                continue
            prefix = []
            if stage == "stage3":
                # A neighbour inside this window may itself be a target bar.
                # Do not expose its original surface stream in that case.
                previous_is_visible = (t == 0 or not bool(target_bars[b, t - 1]))
                next_is_visible = (
                    t + 1 >= target_bars.size(1)
                    or not bool(batch["bar_mask"][b, t + 1])
                    or not bool(target_bars[b, t + 1])
                )
                if previous[b][t] and previous_is_visible:
                    prefix += [prev_marker] + list(previous[b][t])
                if following[b][t] and next_is_visible:
                    prefix += [next_marker] + list(following[b][t])
            elif stage == "stage4":
                # Explicitly mark the subset supplied to the decoder. On a
                # target bar this is exactly the set retained by the encoder.
                prefix += [try_marker] + (list(survivors[b][t]) if survivors else [])
            prefix += list(core_prefixes[b][t])
            inp, lab = make_decoder_sequences(prefix, targets[b][t])
            if not bool(target_bars[b, t]):
                lab = [-100] * len(lab)
            row_inputs.append(inp); row_labels.append(lab)
        inputs.append(row_inputs); labels.append(row_labels)

    ids, attn, labs = pad_decoder_sequences(inputs, labels, tokenizer.surface_decoder_pad_id)
    device = batch["surface_ids"].device
    return ids.to(device), attn.to(device), labs.to(device)


def prepare_stage1_batch(batch, tokenizer, mask_ratio, generator):
    out = dict(batch)
    targets = sample_target_bars(batch["bar_mask"], mask_ratio, generator)
    out["core_ids"], out["core_mask"] = replace_bars_with_mask(
        batch["core_ids"], batch["core_mask"], targets,
        tokenizer.core_encoder_pad_id, tokenizer.core_encoder_vocab["MASK_None"])
    # Surface is unavailable throughout this task.
    sid = torch.full_like(batch["surface_ids"], tokenizer.surface_encoder_pad_id)
    smask = torch.zeros_like(batch["surface_mask"])
    sid[..., 0][batch["bar_mask"]] = tokenizer.surface_encoder_vocab["MASK_None"]
    smask[..., 0][batch["bar_mask"]] = True
    out["surface_ids"], out["surface_mask"] = sid, smask
    out["core_decoder_labels"] = mask_labels_for_target_bars(batch["core_decoder_labels"], targets)
    context = (batch["bar_mask"], torch.zeros_like(batch["bar_mask"]))
    return out, context, targets


def prepare_surface_stage_batch(batch, tokenizer, stage, mask_ratio, generator,
                                inpainting_ratio=0.30):
    out = dict(batch)
    targets = sample_target_bars(batch["bar_mask"], mask_ratio, generator)
    survivors = None

    if stage in ("stage2", "stage3"):
        out["surface_ids"], out["surface_mask"] = replace_bars_with_mask(
            batch["surface_ids"], batch["surface_mask"], targets,
            tokenizer.surface_encoder_pad_id, tokenizer.surface_encoder_vocab["MASK_None"])
    elif stage == "stage4":
        if not (0.0 < inpainting_ratio < 1.0):
            raise ValueError("inpainting_ratio must be strictly between 0 and 1")
        # Compact each corrupted sequence: no MASK token is inserted. The
        # surface encoder sees only retained events, in their original order.
        sid = torch.full_like(batch["surface_ids"], tokenizer.surface_encoder_pad_id)
        smask = torch.zeros_like(batch["surface_mask"])
        survivors = [[[] for _ in range(targets.size(1))] for _ in range(targets.size(0))]
        encoder_id_to_token = {v: k for k, v in tokenizer.surface_encoder_vocab.items()}
        surface_decoder_vocab = tokenizer.surface_decoder_vocab
        for b in range(targets.size(0)):
            for t in range(targets.size(1)):
                valid = batch["surface_mask"][b, t]
                original = batch["surface_ids"][b, t][valid].tolist()
                kept = original
                if bool(targets[b, t]) and original:
                    n_remove = max(1, int(round(len(original) * inpainting_ratio)))
                    n_remove = min(n_remove, len(original))
                    permutation = torch.randperm(
                        len(original), generator=generator, device=valid.device
                    ).tolist()
                    remove = set(permutation[:n_remove])
                    kept = [tok for i, tok in enumerate(original) if i not in remove]
                # Encoder and decoder vocabularies are independently indexed;
                # translate retained encoder IDs before using them in the decoder prompt.
                survivors[b][t] = [surface_decoder_vocab[encoder_id_to_token[token_id]]
                                   for token_id in kept]
                if kept:
                    sid[b, t, :len(kept)] = torch.as_tensor(kept, dtype=torch.long)
                    smask[b, t, :len(kept)] = True
        out["surface_ids"], out["surface_mask"] = sid, smask
    else:
        raise ValueError(stage)

    out["surface_decoder_input_ids"], out["surface_decoder_attention_mask"], out["surface_decoder_labels"] = (
        build_surface_decoder_batch(batch, tokenizer, stage, targets, survivors)
    )
    context = (batch["bar_mask"], batch["bar_mask"])
    return out, context, targets


def prepare_stage5_batch(batch, tokenizer):
    out = dict(batch)
    all_bars = batch["bar_mask"]
    # Mask all core inputs, and hide every core latent from temporal fusion.
    out["core_ids"], out["core_mask"] = replace_bars_with_mask(
        batch["core_ids"], batch["core_mask"], all_bars,
        tokenizer.core_encoder_pad_id, tokenizer.core_encoder_vocab["MASK_None"])
    out["core_decoder_labels"] = batch["core_decoder_labels"].clone()
    context = (torch.zeros_like(all_bars), all_bars)
    return out, context, all_bars


def build_optimizer(model, lr, weight_decay):
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("No trainable parameters for this stage")
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def build_scheduler(optimizer, total_steps, warmup_steps):
    total_steps = max(1, total_steps)
    warmup_steps = max(0, min(warmup_steps, total_steps - 1))
    def scale(step):
        if warmup_steps and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        return max(0.0, float(total_steps - step) / max(1, total_steps - warmup_steps))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def validate_dataset_token_ids(dataset_dict, tokenizer):
    """Check every stored bar against the vocabularies, not just the first piece."""
    fields = (("core_ids", "core_tokens", tokenizer.core_encoder_vocab),
              ("surface_ids", "surface_tokens", tokenizer.surface_encoder_vocab),
              ("core_decoder_event_ids", "core_tokens", tokenizer.core_decoder_vocab),
              ("surface_decoder_surface_ids", "surface_tokens", tokenizer.surface_decoder_vocab))
    for split_name in ("train", "validation", "test"):
        for piece in dataset_dict[split_name]:
            for bar_i, bar in enumerate(piece["bars"]):
                for id_field, token_field, vocab in fields:
                    expected = [vocab[x] for x in bar[token_field]]
                    if list(bar[id_field]) != expected:
                        raise ValueError(f"Token ID mismatch: {split_name}/{piece['piece_id']}/bar {bar_i}/{id_field}")
                expected_prefix = [tokenizer.surface_decoder_vocab[x]
                                   for x in ["Core", *bar["core_tokens"], "Surface"]]
                if list(bar["surface_decoder_core_prefix_ids"]) != expected_prefix:
                    raise ValueError(f"Surface core-prefix ID mismatch: {split_name}/{piece['piece_id']}/bar {bar_i}")


def run_epoch(model, loader, tokenizer, device, stage, mask_ratio,
              optimizer=None, scheduler=None, grad_clip=1.0, amp=False,
              seed=0, epoch=0, log_interval=100, inpainting_ratio=0.30):
    training = optimizer is not None
    configure_stage(model, stage)
    set_stage_train_eval_modes(model, stage)
    scaler_enabled = bool(amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)

    sums = {"loss": 0.0, "core_loss": 0.0, "surface_loss": 0.0}
    counts = {"tokens": 0, "core_tokens": 0, "surface_tokens": 0}
    total_batches, skipped = 0, 0
    start_time = time.time()

    for step, raw in enumerate(loader):
        batch = move_batch_to_device(raw, device)
        generator = torch.Generator(device=device)
        generator.manual_seed(seed + epoch * 100003 + step)
        core_tokens, surface_tokens = 0, 0
        if stage == "stage1":
            prepared, context, _ = prepare_stage1_batch(batch, tokenizer, mask_ratio, generator)
            core_tokens = int(prepared["core_decoder_labels"].ne(-100).sum())
            surface_tokens = 0
        elif stage in ("stage2", "stage3", "stage4"):
            surface_prepared, surface_context, _ = prepare_surface_stage_batch(
                batch, tokenizer, stage, mask_ratio, generator, inpainting_ratio
            )

            # Independent Stage 1-style preparation for core rehearsal.
            rehearsal_generator = torch.Generator(device=device)
            rehearsal_generator.manual_seed(
                seed + epoch * 100003 + step + 50000000
            )
            core_prepared, core_context, _ = prepare_stage1_batch(
                batch, tokenizer, mask_ratio, rehearsal_generator
            )
            core_tokens = int(
                core_prepared["core_decoder_labels"].ne(-100).sum()
            )
            surface_tokens = int(
                surface_prepared["surface_decoder_labels"].ne(-100).sum()
            )
        elif stage == "stage5":
            prepared, context, _ = prepare_stage5_batch(batch, tokenizer)
            core_tokens = int(prepared["core_decoder_labels"].ne(-100).sum())
            surface_tokens = 0
        else:
            raise ValueError(stage)

        n_tokens = core_tokens + surface_tokens
        if n_tokens == 0:
            skipped += 1
            continue

        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=scaler_enabled):
                if stage in ("stage2", "stage3", "stage4"):
                    # Main surface-learning objective.
                    surface_output = model(
                        caption_embeddings=batch["caption_embeddings"],
                        batch=surface_prepared,
                        decode_core=False,
                        decode_surface=True,
                        surface_context_masks=surface_context,
                    )
                    # Auxiliary Stage 1-style core reconstruction objective.
                    core_output = model(
                        caption_embeddings=batch["caption_embeddings"],
                        batch=core_prepared,
                        decode_core=True,
                        decode_surface=False,
                        core_context_masks=core_context,
                    )
                    surface_loss = surface_output["surface_loss"]
                    core_loss = core_output["core_loss"]
                    lambda_core = 0.1
                    loss = surface_loss + lambda_core * core_loss
                elif stage == "stage1":
                    output = model(
                        caption_embeddings=batch["caption_embeddings"],
                        batch=prepared,
                        decode_core=True,
                        decode_surface=False,
                        core_context_masks=context,
                    )
                    core_loss = output["core_loss"]
                    surface_loss = None
                    loss = core_loss
                elif stage == "stage5":
                    output = model(
                        caption_embeddings=batch["caption_embeddings"],
                        batch=prepared,
                        decode_core=True,
                        decode_surface=False,
                        core_context_masks=context,
                    )
                    core_loss = output["core_loss"]
                    surface_loss = None
                    loss = core_loss
                # end if stage
            # end autograd
            if training:
                if scaler_enabled:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g["params"]], grad_clip)
                    scaler.step(optimizer); scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g["params"]], grad_clip)
                    optimizer.step()
                if scheduler is not None:
                    scheduler.step()

        total_batches += 1
        sums["loss"] += float(loss.detach()) * n_tokens
        counts["tokens"] += n_tokens
        if core_loss is not None:
            sums["core_loss"] += float(core_loss.detach()) * core_tokens
            counts["core_tokens"] += core_tokens
        if surface_loss is not None:
            sums["surface_loss"] += float(surface_loss.detach()) * surface_tokens
            counts["surface_tokens"] += surface_tokens

        if training and log_interval and (step + 1) % log_interval == 0:
            print(f"  step {step + 1}/{len(loader)} | loss={sums['loss']/max(1, counts['tokens']):.5f}")

    elapsed = time.time() - start_time
    return {
        "loss": sums["loss"] / max(1, counts["tokens"]),
        "core_loss": (sums["core_loss"] / counts["core_tokens"] if counts["core_tokens"] else None),
        "surface_loss": (sums["surface_loss"] / counts["surface_tokens"] if counts["surface_tokens"] else None),
        **counts, "batches": total_batches, "skipped_batches": skipped,
        "seconds": elapsed,
    }


def tokenizer_vocabs(tokenizer):
    return {name: getattr(tokenizer, name) for name in (
        "core_encoder_vocab", "surface_encoder_vocab", "core_decoder_vocab", "surface_decoder_vocab")}


def save_checkpoint(path, model, optimizer, scheduler, stage, epoch,
                    global_epoch, best_val, args, tokenizer):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer else None,
        "scheduler": scheduler.state_dict() if scheduler else None,
        "stage": stage, "epoch": epoch, "global_epoch": global_epoch,
        "best_val": best_val, "args": vars(args),
        "tokenizer_vocabs": tokenizer_vocabs(tokenizer),
        "rng_state": {
            "python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }, path)


def load_checkpoint(path, model, device, restore_rng=True):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    rng = ckpt.get("rng_state")
    if restore_rng and rng:
        random.setstate(rng["python"]); np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"].cpu())
        if torch.cuda.is_available() and rng.get("cuda") is not None:
            torch.cuda.set_rng_state_all([x.cpu() for x in rng["cuda"]])
    return ckpt


def append_metrics(path, row):
    fields = ["global_epoch", "stage", "stage_epoch", "train_loss", "val_loss",
              "train_core_loss", "val_core_loss", "train_surface_loss", "val_surface_loss",
              "train_tokens", "val_tokens", "train_core_tokens", "val_core_tokens",
              "train_surface_tokens", "val_surface_tokens", "train_seconds", "val_seconds", "learning_rate"]
    has_content = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not has_content: writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fields})


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-path", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--resume", default=None, help="Resume from last.pt or any stage checkpoint")
    for s, default in ((1,30),(2,30),(3,5),(4,5),(5,5)):
        p.add_argument(f"--stage{s}-epochs", type=int, default=default)
        p.add_argument(f"--stage{s}-batch-size", type=int, default=(16 if s == 1 else 4))
        p.add_argument(f"--stage{s}-lr", type=float, default=(2e-4 if s == 1 else 5e-5 if s == 2 else 2e-5))
    p.add_argument("--sequence-length", type=int, default=16)
    p.add_argument("--stride", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--max-caption-length", type=int, default=512)
    p.add_argument("--mask-ratio", type=float, default=0.25)
    p.add_argument("--inpainting-ratio", type=float, default=0.30)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--max-bars", type=int, default=16)
    p.add_argument("--core-encoder-max-length", type=int, default=128)
    p.add_argument("--surface-encoder-max-length", type=int, default=2048)
    p.add_argument("--core-decoder-max-length", type=int, default=256)
    p.add_argument("--surface-decoder-max-length", type=int, default=4096)
    p.add_argument("--encoder-layers", type=int, default=3)
    p.add_argument("--temporal-layers", type=int, default=4)
    p.add_argument("--decoder-layers", type=int, default=3)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--ff-dim", type=int, default=2048)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-interval", type=int, default=100)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--beat-res", type=int, default=12)
    p.add_argument("--no-chord-symbols", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    epoch_counts = [getattr(args, f"stage{s}_epochs") for s in range(1, 6)]
    if any(x < 0 for x in epoch_counts) or sum(epoch_counts) == 0:
        raise ValueError("Request at least one non-negative training epoch")
    if not (0.0 < args.mask_ratio < 1.0 and 0.0 < args.inpainting_ratio < 1.0):
        raise ValueError("mask and inpainting ratios must be between 0 and 1")

    set_seed(args.seed)
    outdir = Path(args.output_dir); outdir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    amp = (not args.no_amp and device.type == "cuda")

    tokenizer = build_remi_plus_tokenizer(beat_res=args.beat_res,
                                           use_chord_symbols=not args.no_chord_symbols)
    dataset_dict = load_from_disk(args.dataset_path)
    required = {"train", "validation", "test"}
    if not required.issubset(set(dataset_dict.keys())):
        raise ValueError(f"DatasetDict must contain {sorted(required)}")
    validate_dataset_token_ids(dataset_dict, tokenizer)
    for split in required:
        if "caption_embedding" not in dataset_dict[split].column_names:
            raise ValueError(f"{split} split is missing caption_embedding")
    if not len(dataset_dict["train"]):
        raise ValueError("Training split is empty")
    text_dim = len(dataset_dict["train"][0]["caption_embedding"])

    model = build_coresurf_model(
        tokenizer, text_embedding_dim=text_dim, d_model=args.d_model,
        max_bars=args.max_bars,
        core_encoder_max_length=args.core_encoder_max_length,
        surface_encoder_max_length=args.surface_encoder_max_length,
        core_decoder_max_length=args.core_decoder_max_length,
        surface_decoder_max_length=args.surface_decoder_max_length,
        encoder_layers=args.encoder_layers, temporal_layers=args.temporal_layers,
        decoder_layers=args.decoder_layers, n_heads=args.n_heads,
        ff_dim=args.ff_dim, dropout=args.dropout,
    ).to(device)

    start_stage, start_epoch, global_epoch = "stage1", 0, 0
    resume_ckpt = None
    if args.resume:
        resume_ckpt = load_checkpoint(args.resume, model, device)
        saved_vocabs = resume_ckpt.get("tokenizer_vocabs", {})
        for key, vocab in tokenizer_vocabs(tokenizer).items():
            if key in saved_vocabs and saved_vocabs[key] != vocab:
                raise ValueError(f"Tokenizer vocabulary mismatch: {key}")
        start_stage = resume_ckpt["stage"]
        start_epoch = int(resume_ckpt["epoch"]) + 1
        global_epoch = int(resume_ckpt.get("global_epoch", 0))
        if start_stage not in STAGES:
            raise ValueError(f"Checkpoint has unknown stage {start_stage!r}")

    history_path = outdir / "metrics.csv"
    metrics_jsonl_path = outdir / "metrics.jsonl"
    last_path = outdir / "last.pt"
    if args.resume is None:
        history_path.write_text("")
        metrics_jsonl_path.write_text("")
    resume_reached = args.resume is None

    for stage in STAGES:
        if not resume_reached:
            if stage != start_stage:
                continue
            resume_reached = True
        stage_num = int(stage[-1])
        epochs = getattr(args, f"stage{stage_num}_epochs")
        if epochs == 0:
            continue
        batch_size = getattr(args, f"stage{stage_num}_batch_size")
        lr = getattr(args, f"stage{stage_num}_lr")
        loaders = make_coresurf_dataloaders(
            dataset_dict, tokenizer, batch_size=batch_size,
            sequence_length=args.sequence_length, stride=args.stride,
            num_workers=args.num_workers, max_caption_length=args.max_caption_length)

        configure_stage(model, stage)
        optimizer = build_optimizer(model, lr, args.weight_decay)
        scheduler = build_scheduler(optimizer, max(1, epochs * len(loaders["train"])), args.warmup_steps)
        stage_start = start_epoch if (resume_ckpt is not None and stage == start_stage) else 0
        stage_best = outdir / f"best_{stage}.pt"
        best_val = math.inf

        if resume_ckpt is not None and stage == start_stage:
            best_val = float(resume_ckpt.get("best_val", math.inf))
            if resume_ckpt.get("optimizer") is not None:
                optimizer.load_state_dict(resume_ckpt["optimizer"])
            if resume_ckpt.get("scheduler") is not None:
                try: scheduler.load_state_dict(resume_ckpt["scheduler"])
                except Exception as exc: print(f"Warning: scheduler state not restored: {exc}")
            # Preserve the best checkpoint from the source run, if present.
            source_best = Path(args.resume).resolve().parent / f"best_{stage}.pt"
            if source_best.is_file() and source_best.resolve() != stage_best.resolve():
                shutil.copy2(source_best, stage_best)

        print(f"\n{stage.upper()} | epochs={epochs} | batch={batch_size} | lr={lr:g} | trainable={count_trainable_parameters(model):,}")
        best_exists = stage_best.exists()
        for stage_epoch in range(stage_start, epochs):
            global_epoch += 1
            train = run_epoch(model, loaders["train"], tokenizer, device, stage,
                              args.mask_ratio, optimizer, scheduler, args.grad_clip,
                              amp, args.seed + 17, stage_epoch, args.log_interval,
                              args.inpainting_ratio)
            valid = run_epoch(model, loaders["validation"], tokenizer, device, stage,
                              args.mask_ratio, None, None, args.grad_clip, amp,
                              args.seed + 1000003, stage_epoch, 0,
                              args.inpainting_ratio)
            row = {
                "global_epoch": global_epoch, "stage": stage, "stage_epoch": stage_epoch + 1,
                "train_loss": train["loss"], "val_loss": valid["loss"],
                "train_core_loss": train["core_loss"], "val_core_loss": valid["core_loss"],
                "train_surface_loss": train["surface_loss"], "val_surface_loss": valid["surface_loss"],
                "train_tokens": train["tokens"], "val_tokens": valid["tokens"],
                "train_core_tokens": train["core_tokens"], "val_core_tokens": valid["core_tokens"],
                "train_surface_tokens": train["surface_tokens"], "val_surface_tokens": valid["surface_tokens"],
                "train_seconds": round(train["seconds"], 2), "val_seconds": round(valid["seconds"], 2),
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
            append_metrics(history_path, row)
            with metrics_jsonl_path.open("a") as f:
                f.write(json.dumps({**row, "train": train, "validation": valid}, default=str) + "\n")
            print(f"  epoch {stage_epoch+1}/{epochs} | train {train['loss']:.5f} | val {valid['loss']:.5f} | tokens {train['tokens']:,}/{valid['tokens']:,}")

            if valid["loss"] < best_val:
                best_val = valid["loss"]
                save_checkpoint(stage_best, model, optimizer, scheduler, stage,
                                stage_epoch, global_epoch, best_val, args, tokenizer)
                best_exists = True
                print(f"  saved {stage_best.name}")
            save_checkpoint(last_path, model, optimizer, scheduler, stage,
                            stage_epoch, global_epoch, best_val, args, tokenizer)

        if not best_exists:
            raise RuntimeError(f"No best checkpoint available for {stage}; validation did not produce a checkpoint")
        # Continue from the best validation weights, but create a fresh optimizer
        # for the next stage's trainable parameter subset.
        best = torch.load(stage_best, map_location=device, weights_only=False)
        model.load_state_dict(best["model"])
        resume_ckpt = None
        start_epoch = 0

    torch.save({"model": model.state_dict(), "d_model": args.d_model,
                "text_embedding_dim": text_dim,
                "tokenizer_vocabs": tokenizer_vocabs(tokenizer),
                "args": vars(args)}, outdir / "final_model.pt")
    print(f"\nTraining finished. Outputs: {outdir.resolve()}")


if __name__ == "__main__":
    main()
