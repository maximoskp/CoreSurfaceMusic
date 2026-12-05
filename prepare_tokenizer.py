import re
from bisect import bisect_right
import mir_eval.chord
import symusic
from miditok import REMI, TokenizerConfig

CORE_PREFIXES = ("Position_", "Tempo_", "Program_", "TimeSig_", "Chord_", "Root_")
CORE_MARKERS = {"Instruments", "Chords", "Chord"}
CORE_START = "Core"

SURFACE_PREFIXES = ("Position_", "Program_", "Pitch_", "Velocity_", "Duration_", "PitchDrum_", "Tempo_", "TimeSig")
SURFACE_START = "Surface"

def build_core_vocab(tokenizer):
    """Create a stable, compact vocabulary for the core model."""
    tokens = {
        token
        for token in tokenizer.vocab
        if token.startswith(CORE_PREFIXES)
        or token in CORE_MARKERS
    }
    return {token: i for i, token in enumerate(sorted(tokens))}
# end build_core_vocab

def build_surface_vocab(tokenizer):
    tokens = {
        token
        for token in tokenizer.vocab
        if (
            token.startswith(SURFACE_PREFIXES)
        )
    }

    return {
        token: i
        for i, token in enumerate(sorted(tokens))
    }
# end build_surface_vocab

def encode_bar(bar_ids, tokenizer):

    # id_to_token = tokenizer.id_to_token

    surface_id = tokenizer.vocab["Surface"]

    try:
        surface_index = bar_ids.index(surface_id)
    except ValueError:
        raise ValueError("Missing Surface boundary token")

    core_ids = []
    surface_ids = []

    # Starting from 1 leaves "Core" token out
    for token_id in bar_ids[1:surface_index]:
        token = tokenizer.id_to_token[token_id]
        core_ids.append(tokenizer.core_vocab[token])

    for token_id in bar_ids[surface_index + 1:]:
        token = tokenizer.id_to_token[token_id]
        # make sure that "Tempo_" events are not included - only in bar start
        if not token.startswith("Tempo_"):
            surface_ids.append(tokenizer.surface_vocab[token])

    return {
        "full_ids": list(bar_ids),
        "core_ids": core_ids,
        "surface_ids": surface_ids,
    }
# end encode_bar

class REMIPlusTokenizer(REMI):
    def encode_bar(self, bar_ids):
        return encode_bar(bar_ids, self)

def build_remi_plus_tokenizer(
    beat_res: int = 12,
    use_chord_symbols: bool = True,
) -> REMIPlusTokenizer:
    config = TokenizerConfig(
        beat_res={(0, 12): beat_res},
        use_programs=True,
        one_token_stream_for_programs=True,
        use_time_signatures=True,
        delete_equal_successive_time_sig_tokens=False,  # Explicit TimeSig in every bar
        use_tempos=True,
        use_chords=False,  # Disable MidiTok's slow rule-based chord detector
    )
    tokenizer = REMIPlusTokenizer(config)

    # Register normalized chord tokens into the tokenizer vocabulary
    if use_chord_symbols:
        chord_vocab = ["Chord_N"] + [f"Chord_{r}:{q}" for r in ROOTS for q in QUALITIES]
    else:
        chord_vocab = ["Chord"]
        chord_vocab.extend(f"Root_{root_pc}" for root_pc in range(12))
        chord_vocab.extend(f"Chord_PC_{pc}" for pc in range(12))
    marker_tokens = [
        "Core", "Surface", "Instruments", "Chords",
        "Previous_bar", "Next_bar", "Try_to_include",
    ]
    for token_str in chord_vocab + marker_tokens:
        if token_str not in tokenizer.vocab:
            tokenizer.add_to_vocab(token_str)

    core_vocab = build_core_vocab(tokenizer)
    surface_vocab = build_surface_vocab(tokenizer)

    tokenizer.core_vocab = core_vocab
    tokenizer.surface_vocab = surface_vocab

    id_to_token = {idx: token for token, idx in tokenizer.vocab.items()}
    core_id_to_token = {idx: token for token, idx in core_vocab.items()}
    surface_id_to_token = {idx: token for token, idx in surface_vocab.items()}

    tokenizer.id_to_token = id_to_token
    tokenizer.core_id_to_token = core_id_to_token
    tokenizer.surface_id_to_token = surface_id_to_token
    
    return tokenizer
# end build_remi_plus_tokenizer