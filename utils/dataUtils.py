from datasets import Dataset, DatasetDict
import os
from utils.lakhParser import process_lakh_midicaps_row
from pathlib import Path

def prepare_piece(
    sample_row,
    tokenizer,
    piece_id,
):
    processed = process_lakh_midicaps_row(
        sample_row,
        tokenizer,
        beat_res=12,
    )

    # Adapt these two fields if the actual return structure differs.
    caption = processed["caption"]
    raw_bars = processed["bars"]

    surface_id = tokenizer.vocab["Surface"]

    bars = []

    for bar_index, bar_ids in enumerate(raw_bars):

        try:
            surface_index = bar_ids.index(surface_id)
        except ValueError:
            raise ValueError(
                f"Piece {piece_id}, bar {bar_index}: "
                "missing Surface marker"
            )
        
        encoded = tokenizer.encode_bar(bar_ids)

        bars.append({
            "bar_index": bar_index,
            "full_ids": encoded['full_ids'],
            "core_ids": encoded['core_ids'],
            "surface_ids": encoded['surface_ids'],
        })

    return {
        "piece_id": str(piece_id),
        "caption": caption,
        "num_bars": len(bars),
        "bars": bars,
    }
# end prepare_piece

def make_piece_generator(
    source_dataset,
    tokenizer
):
    os.makedirs('data', exist_ok=True)
    log_file_path = os.path.join('data', 'skipped_source_records.log')
    def generate():

        for idx, row in enumerate(source_dataset):

            # Prefer a persistent source identifier if available.
            piece_id = row.get("id", idx)

            try:
                piece = prepare_piece(
                    sample_row=row,
                    tokenizer=tokenizer,
                    piece_id=piece_id
                )

                yield piece

            except Exception as exc:
                message = f"Skipping source record {idx}: {exc}"
                print(message)
                with open(log_file_path, 'a', encoding='utf-8') as log_file:
                    log_file.write(f"{message}\n")

    return generate
# end make_piece_generator

def make_dataset_generator(d, tokenizer, save_path=None):
    generator = make_piece_generator(
        d,
        tokenizer
    )
    pieces = Dataset.from_generator(generator)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        pieces.save_to_disk(save_path)
    return pieces
# end make_dataset_generator

def make_splits_generator(d, tokenizer, save_path=None):
    pieces = make_dataset_generator(
        d,
        tokenizer,
        save_path=None
    )

    split_1 = pieces.train_test_split(
        test_size=0.20,
        seed=42,
    )

    split_2 = split_1["test"].train_test_split(
        test_size=0.50,
        seed=42,
    )

    dataset = DatasetDict({
        "train": split_1["train"],
        "validation": split_2["train"],
        "test": split_2["test"],
    })

    if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            dataset.save_to_disk(save_path)
    return dataset
