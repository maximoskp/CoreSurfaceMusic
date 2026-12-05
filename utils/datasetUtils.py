import torch
from torch.utils.data import Dataset

class CoreSurfSequenceDataset(Dataset):

    def __init__(
        self,
        hf_dataset,
        sequence_length=16,
        stride=None,
    ):

        self.dataset = hf_dataset
        self.sequence_length = sequence_length

        if stride is None:
            stride = sequence_length

        self.stride = stride

        self.windows = []

        for piece_idx, piece in enumerate(hf_dataset):

            num_bars = piece["num_bars"]

            for start in range(
                0,
                num_bars,
                self.stride,
            ):

                end = min(
                    start + sequence_length,
                    num_bars,
                )

                if end <= start:
                    continue

                self.windows.append((
                    piece_idx,
                    start,
                    end,
                ))
    # end init

    def __len__(self):
        return len(self.windows)
    # end len

    def __getitem__(self, idx):

        piece_idx, start, end = self.windows[idx]

        piece = self.dataset[piece_idx]

        bars = piece["bars"][start:end]

        return {
            "piece_id": piece["piece_id"],
            "caption": piece["caption"],

            "bar_indices": [
                bar["bar_index"]
                for bar in bars
            ],

            "core_ids": [
                bar["core_ids"]
                for bar in bars
            ],

            "surface_ids": [
                bar["surface_ids"]
                for bar in bars
            ],

            "num_bars": len(bars),
        }
    # end getitem
# end CoreSurfSequenceDataset

def coresurf_collate_fn(batch):

    batch_size = len(batch)

    max_bars = max(
        item["num_bars"]
        for item in batch
    )

    max_core_len = max(
        len(bar)
        for item in batch
        for bar in item["core_ids"]
    )

    max_surface_len = max(
        1,
        max(
            len(bar)
            for item in batch
            for bar in item["surface_ids"]
        )
    )

    # Padding ID = 0 for now.
    # We will use masks to distinguish padding
    # from genuine occurrences of token ID 0.

    core = torch.zeros(
        batch_size,
        max_bars,
        max_core_len,
        dtype=torch.long,
    )

    surface = torch.zeros(
        batch_size,
        max_bars,
        max_surface_len,
        dtype=torch.long,
    )

    core_mask = torch.zeros_like(
        core,
        dtype=torch.bool,
    )

    surface_mask = torch.zeros_like(
        surface,
        dtype=torch.bool,
    )

    bar_mask = torch.zeros(
        batch_size,
        max_bars,
        dtype=torch.bool,
    )

    for b, item in enumerate(batch):

        for t, (core_ids, surface_ids) in enumerate(
            zip(
                item["core_ids"],
                item["surface_ids"],
            )
        ):

            core_len = len(core_ids)
            surface_len = len(surface_ids)

            core[b, t, :core_len] = torch.tensor(
                core_ids,
                dtype=torch.long,
            )

            surface[b, t, :surface_len] = torch.tensor(
                surface_ids,
                dtype=torch.long,
            )

            core_mask[b, t, :core_len] = True
            surface_mask[b, t, :surface_len] = True

            bar_mask[b, t] = True

    return {
        "core_ids": core,
        "surface_ids": surface,

        "core_mask": core_mask,
        "surface_mask": surface_mask,
        "bar_mask": bar_mask,

        "captions": [
            item["caption"]
            for item in batch
        ],

        "piece_ids": [
            item["piece_id"]
            for item in batch
        ],

        "bar_indices": [
            item["bar_indices"]
            for item in batch
        ],
    }
# end coresurf_collate_fn
