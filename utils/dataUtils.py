from datasets import Dataset, DatasetDict
import os
import torch
from utils.lakhParser import process_lakh_midicaps_row
from pathlib import Path
from models.text_models import E5TextEncoder

if torch.cuda.is_available():
    if torch.cuda.device_count() > 2:
        device = torch.device("cuda:2")
    else:
        device = torch.device("cuda")  # Defaults to cuda:0
else:
    device = torch.device("cpu")

model_E5 = E5TextEncoder(device=device)

def prepare_piece(sample_row, tokenizer, piece_id):
    processed = process_lakh_midicaps_row(
        sample_row,
        tokenizer,
        beat_res=12,
    )

    caption = processed["caption"]
    raw_bars = processed["bars"]

    bars = []

    caption_embedding = model_E5.encode([caption])[0].cpu().tolist()

    for bar_index, bar_ids in enumerate(raw_bars):
        encoded = tokenizer.encode_bar(bar_ids)

        bars.append({
            "bar_index": bar_index,
            **encoded,
        })

    return {
        "piece_id": str(piece_id),
        "caption": caption,
        "caption_embedding": caption_embedding,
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
