"""Dataset and collation utilities for CoreSurf.

The dataset stores uncorrupted per-bar representations. Stage-specific masking,
inpainting and decoder prompts are constructed in train_coresurf.py so that
corruption is resampled each epoch rather than frozen in the dataset.
"""
from __future__ import annotations

from functools import partial
from typing import Dict, List, Sequence

import torch
from torch.utils.data import Dataset, DataLoader


def make_decoder_sequences(prefix_ids: Sequence[int], target_ids: Sequence[int], ignore_index: int = -100):
    """Shift a prefix + target into teacher-forced decoder inputs and labels."""
    prefix_ids = list(prefix_ids)
    target_ids = list(target_ids)
    if not prefix_ids:
        raise ValueError("prefix_ids must not be empty")
    if not target_ids:
        raise ValueError("target_ids must not be empty")
    inputs = prefix_ids + target_ids[:-1]
    labels = [ignore_index] * (len(prefix_ids) - 1) + target_ids
    assert len(inputs) == len(labels)
    return inputs, labels


class CoreSurfSequenceDataset(Dataset):
    """Piece windows with uncorrupted component streams and raw bar context."""

    def __init__(self, hf_dataset, tokenizer, sequence_length=16, stride=None):
        self.dataset = hf_dataset
        self.tokenizer = tokenizer
        self.sequence_length = int(sequence_length)
        self.stride = int(stride if stride is not None else sequence_length)
        if self.sequence_length <= 0 or self.stride <= 0:
            raise ValueError("sequence_length and stride must be positive")

        self.windows = []
        for piece_idx, piece in enumerate(hf_dataset):
            bars = piece["bars"]
            if len(bars) != int(piece["num_bars"]):
                raise ValueError(f"Inconsistent number of bars in piece {piece['piece_id']!r}")
            for start in range(0, len(bars), self.stride):
                end = min(start + self.sequence_length, len(bars))
                if end > start:
                    self.windows.append((piece_idx, start, end))

        self.core_start_id = tokenizer.core_decoder_vocab["Core"]
        self.core_end_id = tokenizer.core_decoder_vocab["Surface"]
        self.surface_eos_id = tokenizer.surface_decoder_vocab["EOS_None"]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        piece_idx, start, end = self.windows[idx]
        piece = self.dataset[piece_idx]
        all_bars = piece["bars"]
        bars = all_bars[start:end]

        core_ids, surface_ids = [], []
        core_decoder_inputs, core_decoder_labels = [], []
        surface_core_prefixes, surface_targets = [], []
        previous_surface_ids, next_surface_ids = [], []

        for global_idx in range(start, end):
            bar = all_bars[global_idx]
            core_ids.append(list(bar["core_ids"]))
            surface_ids.append(list(bar["surface_ids"]))

            # Neighbours are looked up against the whole piece, not the window.
            previous_surface_ids.append(
                list(all_bars[global_idx - 1]["surface_decoder_surface_ids"])
                if global_idx > 0 else []
            )
            next_surface_ids.append(
                list(all_bars[global_idx + 1]["surface_decoder_surface_ids"])
                if global_idx + 1 < len(all_bars) else []
            )

            core_input, core_labels = make_decoder_sequences(
                [self.core_start_id],
                list(bar["core_decoder_event_ids"]) + [self.core_end_id],
            )
            core_decoder_inputs.append(core_input)
            core_decoder_labels.append(core_labels)

            surface_core_prefixes.append(list(bar["surface_decoder_core_prefix_ids"]))
            surface_targets.append(
                list(bar["surface_decoder_surface_ids"]) + [self.surface_eos_id]
            )

        return {
            "piece_id": piece["piece_id"],
            "caption": piece.get("caption", ""),
            "caption_embedding": piece["caption_embedding"],
            "bar_indices": [int(bar.get("bar_index", start + i)) for i, bar in enumerate(bars)],
            "num_bars": len(bars),
            "core_ids": core_ids,
            "surface_ids": surface_ids,
            "core_decoder_input_ids": core_decoder_inputs,
            "core_decoder_labels": core_decoder_labels,
            # Kept as Python lists until stage-specific prompts are built.
            "surface_core_prefix_ids": surface_core_prefixes,
            "surface_target_ids": surface_targets,
            "previous_surface_ids": previous_surface_ids,
            "next_surface_ids": next_surface_ids,
        }


def _pad_3d(sequences: List[List[List[int]]], pad_value: int):
    """Pad [batch][bars][tokens] to [B,T,L] and return True=real-token mask."""
    batch_size = len(sequences)
    max_t = max((len(x) for x in sequences), default=0)
    max_l = max(1, max((len(seq) for item in sequences for seq in item), default=0))
    ids = torch.full((batch_size, max_t, max_l), int(pad_value), dtype=torch.long)
    mask = torch.zeros((batch_size, max_t, max_l), dtype=torch.bool)
    for b, item in enumerate(sequences):
        for t, seq in enumerate(item):
            if seq:
                ids[b, t, :len(seq)] = torch.as_tensor(seq, dtype=torch.long)
                mask[b, t, :len(seq)] = True
    return ids, mask


def coresurf_collate_fn(batch, tokenizer, text_tokenizer=None, max_caption_length=128):
    if not batch:
        raise ValueError("Cannot collate an empty batch")
    batch_size = len(batch)
    max_bars = max(item["num_bars"] for item in batch)

    core_ids, core_mask = _pad_3d([x["core_ids"] for x in batch], tokenizer.core_encoder_pad_id)
    surface_ids, surface_mask = _pad_3d([x["surface_ids"] for x in batch], tokenizer.surface_encoder_pad_id)
    core_in, core_attn = _pad_3d([x["core_decoder_input_ids"] for x in batch], tokenizer.core_decoder_pad_id)
    core_labels, _ = _pad_3d([x["core_decoder_labels"] for x in batch], -100)
    
    bar_mask = torch.zeros((batch_size, max_bars), dtype=torch.bool)
    for b, item in enumerate(batch):
        bar_mask[b, :item["num_bars"]] = True

    captions = [x["caption"] for x in batch]
    caption_embeddings = torch.as_tensor([x["caption_embedding"] for x in batch], dtype=torch.float32)
    if caption_embeddings.ndim != 2 or caption_embeddings.shape[0] != batch_size:
        raise ValueError(f"caption_embedding must batch to [B,D], got {tuple(caption_embeddings.shape)}")

    caption_data = {}
    if text_tokenizer is not None:
        encoded = text_tokenizer(captions, padding=True, truncation=True,
                                 max_length=max_caption_length, return_tensors="pt")
        caption_data = {"caption_input_ids": encoded["input_ids"],
                        "caption_attention_mask": encoded["attention_mask"].bool()}

    return {
        "core_ids": core_ids, "core_mask": core_mask,
        "surface_ids": surface_ids, "surface_mask": surface_mask,
        "core_decoder_input_ids": core_in,
        "core_decoder_attention_mask": core_attn,
        "core_decoder_labels": core_labels,
        "bar_mask": bar_mask,
        "caption_embeddings": caption_embeddings,
        "captions": captions,
        "piece_ids": [x["piece_id"] for x in batch],
        "bar_indices": [x["bar_indices"] for x in batch],
        # Raw token lists are deliberately retained for dynamic prompt assembly.
        "surface_core_prefix_ids": [x["surface_core_prefix_ids"] for x in batch],
        "surface_target_ids": [x["surface_target_ids"] for x in batch],
        "previous_surface_ids": [x["previous_surface_ids"] for x in batch],
        "next_surface_ids": [x["next_surface_ids"] for x in batch],
        **caption_data,
    }


def make_coresurf_dataloaders(dataset_dict, tokenizer, text_tokenizer=None,
                              batch_size=8, sequence_length=16, stride=8,
                              num_workers=4, max_caption_length=128, **_unused):
    """Build train/validation/test loaders. Legacy context kwargs are ignored."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    collate = partial(coresurf_collate_fn, tokenizer=tokenizer,
                      text_tokenizer=text_tokenizer,
                      max_caption_length=max_caption_length)
    loaders = {}
    for split in ("train", "validation", "test"):
        ds = CoreSurfSequenceDataset(dataset_dict[split], tokenizer,
                                     sequence_length=sequence_length, stride=stride)
        loaders[split] = DataLoader(
            ds, batch_size=batch_size, shuffle=(split == "train"),
            num_workers=num_workers, collate_fn=collate,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=(num_workers > 0), drop_last=False,
        )
    return loaders
