import random

import torch
from torch.utils.data import Dataset, DataLoader
from functools import partial
import numpy as np

def select_random_ids(ids, percentage):
    """Return a random subset containing `percentage` of `ids`.

    The percentage must be between 0 and 1; fractional item counts are
    rounded down to the nearest whole item.
    """
    if not 0 <= percentage <= 1:
        raise ValueError("percentage must be between 0 and 1")

    return random.sample(ids, int(len(ids) * percentage))
# end select_random_ids

def make_decoder_sequences(
    prefix_ids,
    target_ids,
    ignore_index=-100,
):
    """
    Construct explicitly shifted autoregressive input-target sequences.

    prefix_ids:
        Conditioning tokens, including the final token from which
        the first target token must be predicted.

    target_ids:
        Tokens to be generated, including the end-of-sequence token.

    Returns:
        input_ids:
            prefix_ids + target_ids[:-1]

        labels:
            [-100] * (len(prefix_ids) - 1) + target_ids

    The two sequences have exactly the same length.
    """

    if not prefix_ids:
        raise ValueError("prefix_ids must not be empty")

    if not target_ids:
        raise ValueError("target_ids must not be empty")

    prefix_ids = list(prefix_ids)
    target_ids = list(target_ids)

    input_ids = prefix_ids + target_ids[:-1]

    labels = (
        [ignore_index] * (len(prefix_ids) - 1)
        + target_ids
    )

    assert len(input_ids) == len(labels)

    return input_ids, labels
# end make_decoder_sequences

class CoreSurfSequenceDataset(Dataset):

    def __init__(
        self,
        hf_dataset,
        tokenizer,
        sequence_length=16,
        stride=None,
        use_surface_previous=0, # percentage between 0 and 1
        use_surface_next=0, # percentage between 0 and 1
        use_surface_try_to_include=0 # percentage between 0 and 1
    ):
        self.dataset = hf_dataset
        self.tokenizer = tokenizer
        self.sequence_length = sequence_length
        self.use_surface_previous = use_surface_previous
        self.use_surface_next = use_surface_next
        if use_surface_try_to_include < 0 or use_surface_try_to_include > 1:
            raise ValueError("0 <= use_surface_try_to_include <= 1")
        self.use_surface_try_to_include = use_surface_try_to_include

        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive")

        if stride is None:
            stride = sequence_length

        if stride <= 0:
            raise ValueError("stride must be positive")

        self.stride = stride
        self.windows = []

        # -----------------------------------------------------
        # Construct windows at the piece level.
        # -----------------------------------------------------

        for piece_idx, piece in enumerate(hf_dataset):

            num_bars = len(piece["bars"])

            if num_bars != piece["num_bars"]:
                raise ValueError(
                    f"Inconsistent number of bars in piece "
                    f"{piece['piece_id']}"
                )

            for start in range(0, num_bars, self.stride):

                end = min(
                    start + self.sequence_length,
                    num_bars,
                )

                if end > start:
                    self.windows.append(
                        (piece_idx, start, end)
                    )

    # end init

    def __len__(self):
        return len(self.windows)

    # end len

    def __getitem__(self, idx):

        piece_idx, start, end = self.windows[idx]

        piece = self.dataset[piece_idx]
        all_bars = piece["bars"]

        bars = all_bars[start:end]

        # -----------------------------------------------------
        # Structural token IDs
        # -----------------------------------------------------

        core_vocab = self.tokenizer.core_decoder_vocab
        surface_vocab = self.tokenizer.surface_decoder_vocab

        core_start_id = core_vocab["Core"]
        core_end_id = core_vocab["Surface"]

        previous_bar_id = surface_vocab["Previous_Bar"]
        next_bar_id = surface_vocab["Next_Bar"]
        try_to_include_bar_id = surface_vocab["Try_To_Include"]
        surface_eos_id = surface_vocab["EOS_None"]

        # -----------------------------------------------------
        # Collect representations
        # -----------------------------------------------------

        core_ids = []
        surface_ids = []

        core_decoder_input_ids = []
        core_decoder_labels = []

        surface_decoder_input_ids = []
        surface_decoder_labels = []

        previous_surface_ids = []
        next_surface_ids = []

        # -----------------------------------------------------
        # Process every bar in the selected window.
        # -----------------------------------------------------

        for global_bar_idx in range(start, end):

            bar = all_bars[global_bar_idx]

            # ================================================
            # Encoder representations
            # ================================================

            core_ids.append(bar["core_ids"])
            surface_ids.append(bar["surface_ids"])

            # ================================================
            # Previous bar context
            # ================================================

            if global_bar_idx == 0:
                previous = []
            else:
                previous = all_bars[global_bar_idx - 1][
                    "surface_decoder_surface_ids"
                ]

            previous_surface_ids.append(previous)

            # ================================================
            # Next bar context
            # ================================================

            if global_bar_idx >= end-1:
                next = []
            else:
                next = all_bars[global_bar_idx + 1][
                    "surface_decoder_surface_ids"
                ]

            next_surface_ids.append(next)

            # ================================================
            # Core decoder
            # ================================================

            # Prefix:
            # Core
            #
            # Target:
            # core events ... Surface

            core_prefix = [core_start_id]

            core_target = (
                bar["core_decoder_event_ids"]
                + [core_end_id]
            )

            core_input, core_labels = make_decoder_sequences(
                core_prefix,
                core_target,
            )

            core_decoder_input_ids.append(core_input)
            core_decoder_labels.append(core_labels)

            # ================================================
            # Surface decoder
            # ================================================

            # Prefix:
            # Previous_Bar
            # previous bar surface events
            # Core
            # current bar core events
            # Surface
            #
            # Target:
            # current bar surface events
            # EOS_None

            surface_prefix = []

            if self.use_surface_previous > np.random.rand():
                surface_prefix += [previous_bar_id] + previous

            if self.use_surface_next > np.random.rand():
                surface_prefix += [next_bar_id] + next

            if self.use_surface_try_to_include > 0:
                surface_prefix += (
                    [try_to_include_bar_id]
                    + select_random_ids(
                        bar["surface_decoder_surface_ids"],
                        self.use_surface_try_to_include
                    )
                )

            surface_prefix += bar["surface_decoder_core_prefix_ids"]

            # surface_prefix = (
            #     bar["surface_decoder_core_prefix_ids"]
            # )

            # if self.use_surface_previous > np.random.rand():
            #     surface_prefix = (
            #         [previous_bar_id]
            #         + previous
            #         + surface_prefix
            #     )

            # if self.use_surface_next > np.random.rand():
            #     surface_prefix = (
            #         [next_bar_id]
            #         + next
            #         + surface_prefix
            #     )

            # if self.use_surface_try_to_include > 0:
            #     surface_prefix = (
            #         [try_to_include_bar_id]
            #         + select_random_ids(
            #             bar["surface_decoder_surface_ids"],
            #             self.use_surface_try_to_include
            #         )
            #         + surface_prefix
            #     )

            surface_target = (
                bar["surface_decoder_surface_ids"]
                + [surface_eos_id]
            )

            surface_input, surface_labels = make_decoder_sequences(
                surface_prefix,
                surface_target,
            )

            surface_decoder_input_ids.append(surface_input)
            surface_decoder_labels.append(surface_labels)

        # -----------------------------------------------------
        # Return one window of bars.
        # -----------------------------------------------------

        return {
            "piece_id": piece["piece_id"],
            "caption": piece["caption"],
            "caption_embedding": piece["caption_embedding"],

            "bar_indices": [
                bar["bar_index"] for bar in bars
            ],

            "num_bars": len(bars),

            # Encoder inputs
            "core_ids": core_ids,
            "surface_ids": surface_ids,

            # Core decoder
            "core_decoder_input_ids": core_decoder_input_ids,
            "core_decoder_labels": core_decoder_labels,

            # Surface decoder
            "surface_decoder_input_ids": surface_decoder_input_ids,
            "surface_decoder_labels": surface_decoder_labels,

            # Useful for debugging and inspection
            "previous_surface_ids": previous_surface_ids,
        }

    # end getitem

# end CoreSurfSequenceDataset


def coresurf_collate_fn(
    batch,
    tokenizer,
    text_tokenizer=None,
    max_caption_length=128,
):

    if not batch:
        raise ValueError("Cannot collate an empty batch")

    batch_size = len(batch)
    max_bars = max(item["num_bars"] for item in batch)

    # ---------------------------------------------------------
    # Padding utility
    # ---------------------------------------------------------

    def pad_3d(sequences, pad_value):
        """
        sequences: list[B][T][L]

        Returns:
            tensor: [B, T, L]
            mask:   [B, T, L]

        The mask is True for actual sequence tokens and False
        for padding positions.
        """

        max_t = max(len(item) for item in sequences)

        max_l = max(
            1,
            max(
                (
                    len(seq)
                    for item in sequences
                    for seq in item
                ),
                default=0,
            ),
        )

        tensor = torch.full(
            (len(sequences), max_t, max_l),
            pad_value,
            dtype=torch.long,
        )

        mask = torch.zeros(
            (len(sequences), max_t, max_l),
            dtype=torch.bool,
        )

        for b, item in enumerate(sequences):

            for t, seq in enumerate(item):

                if len(seq) == 0:
                    continue

                tensor[b, t, :len(seq)] = torch.tensor(
                    seq,
                    dtype=torch.long,
                )

                mask[b, t, :len(seq)] = True

        return tensor, mask

    # ---------------------------------------------------------
    # Encoder inputs
    # ---------------------------------------------------------

    core_ids, core_mask = pad_3d(
        [item["core_ids"] for item in batch],
        tokenizer.core_encoder_pad_id,
    )

    surface_ids, surface_mask = pad_3d(
        [item["surface_ids"] for item in batch],
        tokenizer.surface_encoder_pad_id,
    )

    # ---------------------------------------------------------
    # Core decoder
    # ---------------------------------------------------------

    core_decoder_input_ids, core_decoder_attention_mask = pad_3d(
        [
            item["core_decoder_input_ids"]
            for item in batch
        ],
        tokenizer.core_decoder_pad_id,
    )

    core_decoder_labels, _ = pad_3d(
        [
            item["core_decoder_labels"]
            for item in batch
        ],
        -100,
    )

    # ---------------------------------------------------------
    # Surface decoder
    # ---------------------------------------------------------

    surface_decoder_input_ids, surface_decoder_attention_mask = pad_3d(
        [
            item["surface_decoder_input_ids"]
            for item in batch
        ],
        tokenizer.surface_decoder_pad_id,
    )

    surface_decoder_labels, _ = pad_3d(
        [
            item["surface_decoder_labels"]
            for item in batch
        ],
        -100,
    )

    # ---------------------------------------------------------
    # Bar validity mask
    # ---------------------------------------------------------

    bar_mask = torch.zeros(
        batch_size,
        max_bars,
        dtype=torch.bool,
    )

    for b, item in enumerate(batch):
        bar_mask[b, :item["num_bars"]] = True

    # ---------------------------------------------------------
    # Captions
    # ---------------------------------------------------------

    captions = [
        item["caption"]
        for item in batch
    ]

    caption_data = {}

    if text_tokenizer is not None:

        encoded_captions = text_tokenizer(
            captions,
            padding=True,
            truncation=True,
            max_length=max_caption_length,
            return_tensors="pt",
        )

        caption_data = {
            "caption_input_ids": encoded_captions["input_ids"],
            "caption_attention_mask": (
                encoded_captions["attention_mask"].bool()
            ),
        }

    caption_embeddings = torch.as_tensor(
        [item["caption_embedding"] for item in batch],
        dtype=torch.float32,
    )
    if caption_embeddings.ndim != 2 or caption_embeddings.shape[0] != batch_size:
        raise ValueError(
            "Expected caption embeddings with shape [batch_size, embedding_dim], "
            f"got {tuple(caption_embeddings.shape)}"
        )

    # ---------------------------------------------------------
    # Return batch
    # ---------------------------------------------------------

    return {
        # Encoder inputs
        "core_ids": core_ids,
        "core_mask": core_mask,

        "surface_ids": surface_ids,
        "surface_mask": surface_mask,

        # Core decoder
        "core_decoder_input_ids": core_decoder_input_ids,
        "core_decoder_attention_mask": core_decoder_attention_mask,
        "core_decoder_labels": core_decoder_labels,

        # Surface decoder
        "surface_decoder_input_ids": surface_decoder_input_ids,
        "surface_decoder_attention_mask": surface_decoder_attention_mask,
        "surface_decoder_labels": surface_decoder_labels,

        # Piece/bar information
        "bar_mask": bar_mask,

        "captions": captions,
        "caption_embeddings": caption_embeddings,
        "piece_ids": [
            item["piece_id"] for item in batch
        ],
        "bar_indices": [
            item["bar_indices"] for item in batch
        ],

        **caption_data,
    }

# end coresurf_collate_fn

def make_coresurf_dataloaders(
    dataset_dict,
    tokenizer,
    text_tokenizer=None,
    batch_size=8,
    sequence_length=16,
    stride=8,
    num_workers=4,
    max_caption_length=128,
    use_surface_previous=False,
    use_surface_next=False,
    use_surface_try_to_include=0 # percentage between 0 and 1
):

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    if use_surface_try_to_include < 0 or use_surface_try_to_include > 1:
        raise ValueError("0 <= use_surface_try_to_include <= 1")
    
    collate = partial(
        coresurf_collate_fn,
        tokenizer=tokenizer,
        text_tokenizer=text_tokenizer,
        max_caption_length=max_caption_length,
    )

    loaders = {}

    for split in ("train", "validation", "test"):

        sequence_dataset = CoreSurfSequenceDataset(
            hf_dataset=dataset_dict[split],
            tokenizer=tokenizer,
            sequence_length=sequence_length,
            stride=stride,
            use_surface_previous=use_surface_previous,
            use_surface_next=use_surface_next,
            use_surface_try_to_include=use_surface_try_to_include
        )

        loaders[split] = DataLoader(
            sequence_dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            collate_fn=collate,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=(num_workers > 0),
            drop_last=False,
        )

    return loaders

# end make_coresurf_dataloaders