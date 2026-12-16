#!/usr/bin/env python3
"""Estimate per-stage CUDA memory from the largest-shaped train/validation batches.

The script scans window lengths on CPU, ranks padded batch shapes, then
profiles only the top candidates through the same stage-specific training path
used by train_coresurf.py. It does not write checkpoints or change the dataset.
"""
from __future__ import annotations

import gc
from dataclasses import dataclass

import torch
from datasets import load_from_disk
from tqdm import tqdm

from train_coresurf import (
    STAGES,
    build_optimizer,
    build_scheduler,
    configure_stage,
    count_trainable_parameters,
    move_batch_to_device,
    prepare_stage1_batch,
    prepare_stage5_batch,
    prepare_surface_stage_batch,
    set_seed,
    set_stage_train_eval_modes,
    validate_dataset_token_ids,
)
from utils.datasetUtils import make_coresurf_dataloaders
from utils.tokenizer import build_remi_plus_tokenizer
from models.coresurf_models import build_coresurf_model

'''
notes for carolina
STAGE_BATCH_SIZES = {
    "stage1": 8,
    "stage2": 2,
    "stage3": 2,
    "stage4": 1,
    "stage5": 8,
}

MODEL_CONFIG = {
    "d_model": 1024,
    "max_bars": 16,
    "core_encoder_max_length": 128,
    "surface_encoder_max_length": 2048,
    "core_decoder_max_length": 256,
    "surface_decoder_max_length": 4096,
    "encoder_layers": 4,
    "temporal_layers": 6,
    "decoder_layers": 4,
    "n_heads": 8,
    "ff_dim": 2048,
    "dropout": 0.1,
}

'''


# Fixed diagnostic configuration, matching train_coresurf.sh and the
# train_coresurf.py defaults unless noted.
DATASET_PATH = "./data/selection"
DEVICE = "cuda"
SEED = 42
TOP_K_BATCHES = 10
NUM_WORKERS = 4
SEQUENCE_LENGTH = 16
STRIDE = 8
MAX_CAPTION_LENGTH = 512
MASK_RATIO = 0.25
INPAINTING_RATIO = 0.30
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 500
GRAD_CLIP = 1.0
USE_AMP = True
BEAT_RES = 12
USE_CHORD_SYMBOLS = False

STAGE_BATCH_SIZES = {
    "stage1": 16,
    "stage2": 2,
    "stage3": 2,
    "stage4": 2,
    "stage5": 16,
}
STAGE_LEARNING_RATES = {
    "stage1": 2e-4,
    "stage2": 5e-5,
    "stage3": 2e-5,
    "stage4": 2e-5,
    "stage5": 2e-5,
}

# Model defaults from train_coresurf.py.
MODEL_CONFIG = {
    "d_model": 512,
    "max_bars": 16,
    "core_encoder_max_length": 128,
    "surface_encoder_max_length": 2048,
    "core_decoder_max_length": 256,
    "surface_decoder_max_length": 4096,
    "encoder_layers": 3,
    "temporal_layers": 4,
    "decoder_layers": 3,
    "n_heads": 4,
    "ff_dim": 2048,
    "dropout": 0.1,
}


@dataclass
class Candidate:
    score: int
    index: int
    batch: dict
    shape_summary: str


@dataclass
class WindowShape:
    bars: int
    core_encoder: int
    surface_encoder: int
    core_decoder: int
    surface_decoder: int
    stage3_surface_decoder: int
    stage4_surface_decoder: int


def _surface_decoder_length_bound(batch, stage):
    """Estimate the padded surface-decoder width from uncorrupted CPU data."""
    prefixes = batch["surface_core_prefix_ids"]
    targets = batch["surface_target_ids"]
    previous = batch["previous_surface_ids"]
    following = batch["next_surface_ids"]
    lengths = []

    for b, row in enumerate(prefixes):
        for t, core_prefix in enumerate(row):
            prefix_length = len(core_prefix)
            if stage == "stage3":
                if previous[b][t]:
                    prefix_length += 1 + len(previous[b][t])
                if following[b][t]:
                    prefix_length += 1 + len(following[b][t])
            elif stage == "stage4":
                # The exact survivor count depends on random inpainting. Using
                # every original event is a conservative shape bound.
                prefix_length += 1 + int(batch["surface_mask"][b, t].sum())
            lengths.append(max(1, prefix_length + len(targets[b][t]) - 1))

    return max(lengths, default=1)


def _shape_score(batch, stage):
    """Rank by a Transformer-work proxy based on padded tensor dimensions."""
    batch_size, bars = batch["bar_mask"].shape
    core_encoder_length = batch["core_ids"].shape[-1]
    surface_encoder_length = batch["surface_ids"].shape[-1]
    core_decoder_length = batch["core_decoder_input_ids"].shape[-1]

    if stage in ("stage2", "stage3", "stage4"):
        surface_decoder_length = _surface_decoder_length_bound(batch, stage)
        # These stages make separate surface and core-rehearsal model calls.
        encoder_passes = 2
        decoder_work = core_decoder_length**2 + surface_decoder_length**2
    else:
        surface_decoder_length = 0
        encoder_passes = 1
        decoder_work = core_decoder_length**2

    encoder_work = encoder_passes * (
        core_encoder_length**2 + surface_encoder_length**2
    )
    temporal_work = bars**2
    score = batch_size * bars * (
        encoder_work + decoder_work + temporal_work
    )
    summary = (
        f"B={batch_size}, bars={bars}, core_enc={core_encoder_length}, "
        f"surface_enc={surface_encoder_length}, core_dec={core_decoder_length}, "
        f"surface_dec_bound={surface_decoder_length}"
    )
    return score, summary


def _window_shapes(dataset):
    """Read sequence lengths directly, without collating every loader batch."""
    shapes = []
    current_piece_index = None
    all_bars = None
    for piece_index, start, end in tqdm(
        dataset.windows, desc="Indexing window shapes", unit="window", leave=False
    ):
        if piece_index != current_piece_index:
            all_bars = dataset.dataset[piece_index]["bars"]
            current_piece_index = piece_index
        window_bars = all_bars[start:end]
        core_encoder = max(len(bar["core_ids"]) for bar in window_bars)
        surface_encoder = max(len(bar["surface_ids"]) for bar in window_bars)
        core_decoder = max(
            len(bar["core_decoder_event_ids"]) + 1 for bar in window_bars
        )

        surface_decoder = 1
        stage3_surface_decoder = 1
        stage4_surface_decoder = 1
        for global_index in range(start, end):
            bar = all_bars[global_index]
            core_prefix = len(bar["surface_decoder_core_prefix_ids"])
            target_events = len(bar["surface_decoder_surface_ids"])
            surface_decoder = max(
                surface_decoder, core_prefix + target_events
            )

            stage3_prefix = core_prefix
            if global_index > 0:
                previous = all_bars[global_index - 1]["surface_decoder_surface_ids"]
                if previous:
                    stage3_prefix += 1 + len(previous)
            if global_index + 1 < len(all_bars):
                following = all_bars[global_index + 1]["surface_decoder_surface_ids"]
                if following:
                    stage3_prefix += 1 + len(following)
            stage3_surface_decoder = max(
                stage3_surface_decoder, stage3_prefix + target_events
            )

            surface_events = len(bar["surface_ids"])
            stage4_surface_decoder = max(
                stage4_surface_decoder,
                core_prefix + 1 + surface_events + target_events,
            )

        shapes.append(
            WindowShape(
                bars=end - start,
                core_encoder=core_encoder,
                surface_encoder=surface_encoder,
                core_decoder=core_decoder,
                surface_decoder=surface_decoder,
                stage3_surface_decoder=stage3_surface_decoder,
                stage4_surface_decoder=stage4_surface_decoder,
            )
        )
    return shapes


def _group_shape_score(window_shapes, indices, stage):
    batch_size = len(indices)
    bars = max(window_shapes[index].bars for index in indices)
    core_encoder = max(window_shapes[index].core_encoder for index in indices)
    surface_encoder = max(
        window_shapes[index].surface_encoder for index in indices
    )
    core_decoder = max(window_shapes[index].core_decoder for index in indices)

    if stage in ("stage2", "stage3", "stage4"):
        surface_decoder_field = {
            "stage2": "surface_decoder",
            "stage3": "stage3_surface_decoder",
            "stage4": "stage4_surface_decoder",
        }[stage]
        surface_decoder = max(
            getattr(window_shapes[index], surface_decoder_field)
            for index in indices
        )
        encoder_passes = 2
        decoder_work = core_decoder**2 + surface_decoder**2
    else:
        surface_decoder = 0
        encoder_passes = 1
        decoder_work = core_decoder**2

    encoder_work = encoder_passes * (
        core_encoder**2 + surface_encoder**2
    )
    score = batch_size * bars * (
        encoder_work + decoder_work + bars**2
    )
    summary = (
        f"B={batch_size}, bars={bars}, core_enc={core_encoder}, "
        f"surface_enc={surface_encoder}, core_dec={core_decoder}, "
        f"surface_dec_bound={surface_decoder}"
    )
    return score, summary


def select_largest_batches(loader, stage, split, shape_cache):
    """Rank batch shapes from metadata, then collate only the top candidates."""
    dataset = loader.dataset
    if split not in shape_cache:
        shape_cache[split] = _window_shapes(dataset)
    window_shapes = shape_cache[split]

    if split == "train":
        generator = torch.Generator().manual_seed(SEED + int(stage[-1]))
        order = torch.randperm(len(dataset), generator=generator).tolist()
    else:
        order = list(range(len(dataset)))

    batch_size = loader.batch_size
    top_groups = []
    batch_offsets = range(0, len(order), batch_size)
    for batch_index, offset in enumerate(
        tqdm(
            batch_offsets,
            desc=f"Ranking {split} batches for {stage}",
            unit="batch",
            leave=False,
        )
    ):
        indices = order[offset:offset + batch_size]
        score, shape_summary = _group_shape_score(
            window_shapes, indices, stage
        )
        group = (score, batch_index, indices, shape_summary)
        if len(top_groups) < TOP_K_BATCHES:
            top_groups.append(group)
        else:
            smallest = min(range(len(top_groups)), key=lambda i: top_groups[i][0])
            if score > top_groups[smallest][0]:
                top_groups[smallest] = group

    top_groups.sort(key=lambda item: item[0], reverse=True)
    candidates = []
    for _, batch_index, indices, _ in top_groups:
        raw_batch = loader.collate_fn([dataset[index] for index in indices])
        score, shape_summary = _shape_score(raw_batch, stage)
        candidates.append(
            Candidate(score, batch_index, raw_batch, shape_summary)
        )
    candidates.sort(key=lambda item: item.score, reverse=True)
    if not candidates:
        raise ValueError(f"{split} loader produced no batches for {stage}")
    print(
        f"  selected {len(candidates)} of {len(loader)} {split} batches "
        "using window-shape metadata:"
    )
    for candidate in candidates:
        print(
            f"    batch {candidate.index}: score={candidate.score:,} "
            f"({candidate.shape_summary})"
        )
    return candidates


def _prepare_batch(batch, tokenizer, stage, seed, epoch, step, device):
    generator = torch.Generator(device=device)
    generator.manual_seed(seed + epoch * 100003 + step)

    if stage == "stage1":
        prepared, context, _ = prepare_stage1_batch(
            batch, tokenizer, MASK_RATIO, generator
        )
        return prepared, context, None
    if stage in ("stage2", "stage3", "stage4"):
        surface_prepared, surface_context, _ = prepare_surface_stage_batch(
            batch, tokenizer, stage, MASK_RATIO, generator, INPAINTING_RATIO
        )
        rehearsal_generator = torch.Generator(device=device)
        rehearsal_generator.manual_seed(
            seed + epoch * 100003 + step + 50000000
        )
        core_prepared, core_context, _ = prepare_stage1_batch(
            batch, tokenizer, MASK_RATIO, rehearsal_generator
        )
        return (surface_prepared, surface_context), (core_prepared, core_context), None
    if stage == "stage5":
        prepared, context, _ = prepare_stage5_batch(batch, tokenizer)
        return prepared, context, None
    raise ValueError(f"Unknown stage: {stage}")


def _run_batch(
    raw_batch,
    tokenizer,
    model,
    stage,
    device,
    training,
    optimizer=None,
    scheduler=None,
    scaler=None,
    seed=0,
    step=0,
    previous_outputs=None,
):
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    batch = move_batch_to_device(raw_batch, device)
    first, second, _ = _prepare_batch(
        batch, tokenizer, stage, seed, epoch=0, step=step, device=device
    )

    if stage in ("stage2", "stage3", "stage4"):
        surface_prepared, surface_context = first
        core_prepared, core_context = second
        surface_tokens = int(
            surface_prepared["surface_decoder_labels"].ne(-100).sum()
        )
        core_tokens = int(
            core_prepared["core_decoder_labels"].ne(-100).sum()
        )
    else:
        prepared, context = first, second
        core_tokens = int(prepared["core_decoder_labels"].ne(-100).sum())
        surface_tokens = 0

    if core_tokens + surface_tokens == 0:
        print("      skipped (no supervised tokens)")
        return None, previous_outputs

    if training:
        optimizer.zero_grad(set_to_none=True)

    scaler_enabled = scaler is not None and scaler.is_enabled()
    with torch.set_grad_enabled(training):
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=USE_AMP and device.type == "cuda",
        ):
            if stage in ("stage2", "stage3", "stage4"):
                surface_output = model(
                    caption_embeddings=batch["caption_embeddings"],
                    batch=surface_prepared,
                    decode_core=False,
                    decode_surface=True,
                    surface_context_masks=surface_context,
                )
                core_output = model(
                    caption_embeddings=batch["caption_embeddings"],
                    batch=core_prepared,
                    decode_core=True,
                    decode_surface=False,
                    core_context_masks=core_context,
                )
                loss = surface_output["surface_loss"] + 0.1 * core_output["core_loss"]
            else:
                output = model(
                    caption_embeddings=batch["caption_embeddings"],
                    batch=prepared,
                    decode_core=True,
                    decode_surface=False,
                    core_context_masks=context,
                )
                loss = output["core_loss"]

        if training:
            if scaler_enabled:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for group in optimizer.param_groups for p in group["params"]],
                GRAD_CLIP,
            )
            if scaler_enabled:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            if scheduler is not None:
                scheduler.step()

    torch.cuda.synchronize(device)
    result = {
        "allocated_gib": torch.cuda.max_memory_allocated(device) / (1024**3),
        "reserved_gib": torch.cuda.max_memory_reserved(device) / (1024**3),
    }

    if stage in ("stage2", "stage3", "stage4"):
        current_outputs = (surface_output, core_output)
    else:
        current_outputs = output
    del batch, first, second, loss
    return result, current_outputs


def profile_split(
    candidates,
    split,
    tokenizer,
    model,
    stage,
    device,
    optimizer=None,
    scheduler=None,
    scaler=None,
    seed=0,
):
    training = split == "train"
    measurements = []
    out_of_memory = 0
    previous_outputs = None
    for candidate in candidates:
        try:
            measured, previous_outputs = _run_batch(
                candidate.batch,
                tokenizer,
                model,
                stage,
                device,
                training=training,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                seed=seed,
                step=candidate.index,
                previous_outputs=previous_outputs,
            )
        except torch.cuda.OutOfMemoryError:
            out_of_memory += 1
            allocated = torch.cuda.max_memory_allocated(device) / (1024**3)
            reserved = torch.cuda.max_memory_reserved(device) / (1024**3)
            print(
                f"      {split} batch {candidate.index}: CUDA OOM "
                f"(peak before failure: allocated={allocated:.3f} GiB, "
                f"reserved={reserved:.3f} GiB)"
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            continue
        if measured is None:
            continue
        measurements.append(measured)
        print(
            f"      {split} batch {candidate.index}: "
            f"peak allocated={measured['allocated_gib']:.3f} GiB, "
            f"peak reserved={measured['reserved_gib']:.3f} GiB"
        )

    if not measurements and not out_of_memory:
        raise RuntimeError(f"No measurable {split} batches for {stage}")
    if not measurements:
        return None
    return {
        key: max(item[key] for item in measurements)
        for key in ("allocated_gib", "reserved_gib")
    }


def _format_peak(peak):
    if peak is None:
        return "OOM for all selected batches"
    return f"{peak['allocated_gib']:.3f}/{peak['reserved_gib']:.3f} GiB"


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; this diagnostic requires a GPU")

    device = torch.device(DEVICE)
    set_seed(SEED)
    properties = torch.cuda.get_device_properties(device)
    print(
        f"GPU: {properties.name} | total memory: "
        f"{properties.total_memory / (1024**3):.2f} GiB"
    )
    print(
        f"Dataset: {DATASET_PATH} | top candidates per split: {TOP_K_BATCHES} "
        f"| AMP: {USE_AMP}"
    )
    print("Candidate ranking is a shape heuristic; reported peaks cover selected batches only.")

    tokenizer = build_remi_plus_tokenizer(
        beat_res=BEAT_RES,
        use_chord_symbols=USE_CHORD_SYMBOLS,
    )
    dataset_dict = load_from_disk(DATASET_PATH)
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
        tokenizer,
        text_embedding_dim=text_dim,
        **MODEL_CONFIG,
    ).to(device)

    results = {}
    window_shape_cache = {}
    for stage in STAGES:
        configure_stage(model, stage)
        set_stage_train_eval_modes(model, stage)
        print(
            f"\n{stage.upper()} | batch={STAGE_BATCH_SIZES[stage]} "
            f"| lr={STAGE_LEARNING_RATES[stage]:g} "
            f"| trainable={count_trainable_parameters(model):,}"
        )
        loaders = make_coresurf_dataloaders(
            dataset_dict,
            tokenizer,
            batch_size=STAGE_BATCH_SIZES[stage],
            sequence_length=SEQUENCE_LENGTH,
            stride=STRIDE,
            num_workers=NUM_WORKERS,
            max_caption_length=MAX_CAPTION_LENGTH,
        )
        train_candidates = select_largest_batches(
            loaders["train"], stage, "train", window_shape_cache
        )
        validation_candidates = select_largest_batches(
            loaders["validation"], stage, "validation", window_shape_cache
        )

        optimizer = build_optimizer(
            model, STAGE_LEARNING_RATES[stage], WEIGHT_DECAY
        )
        scheduler = build_scheduler(
            optimizer, max(1, len(train_candidates)), WARMUP_STEPS
        )
        scaler_enabled = USE_AMP and device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)

        # Profile the training candidates first, including backward and one
        # optimizer step per candidate. This initializes AdamW state.
        train_peak = profile_split(
            train_candidates,
            "train",
            tokenizer,
            model,
            stage,
            device,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            seed=SEED + 17,
        )

        # Match run_epoch: validation has gradients disabled but keeps the
        # stage's normal module modes and the train optimizer state allocated.
        valid_peak = profile_split(
            validation_candidates,
            "validation",
            tokenizer,
            model,
            stage,
            device,
            seed=SEED + 1000003,
        )
        results[stage] = {"train": train_peak, "validation": valid_peak}
        print(
            f"  {stage} maximum over selected batches: train allocated/reserved="
            f"{_format_peak(train_peak)}; validation allocated/reserved="
            f"{_format_peak(valid_peak)}"
        )

        del loaders, train_candidates, validation_candidates
        del optimizer, scheduler, scaler
        gc.collect()
        torch.cuda.empty_cache()

    print("\nSummary (peak allocated / reserved GiB)")
    for stage, split_results in results.items():
        print(
            f"  {stage}: train {_format_peak(split_results['train'])}; "
            f"validation {_format_peak(split_results['validation'])}"
        )


if __name__ == "__main__":
    main()