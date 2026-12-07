import re
from bisect import bisect_right
import mir_eval.chord
import symusic
from miditok import REMI, TokenizerConfig

# 1. Normalize raw MidiCaps chord labels into a clean vocabulary
ROOTS = ["C", "C#", "Db", "D", "D#", "Eb", "E", "F", "F#", "Gb", "G", "G#", "Ab", "A", "A#", "Bb", "B"]
# Chord qualities registered in symbol mode; aug7 maps to mir_eval's aug(b7) form.
QUALITIES = ["maj", "min", "aug", "dim", "sus4", "sus2", "7", "maj7", "min7", "minmaj7", "maj6", "min6", "dim7", "hdim7", "aug7", "maj9", "min9", "9", "min11", "11", "maj13", "min13", "13", "1", "5"]

CORE_PREFIXES = ("Position_", "Tempo_", "Program_", "TimeSig_", "Chord_", "Root_", "MASK_", "PAD_")
CORE_MARKERS = ("Core", "Instruments", "Chords", "Chord", "Surface")
CORE_START = "Core"

SURFACE_PREFIXES = ("Position_", "Program_", "Pitch_", "Velocity_", "Duration_", "PitchDrum_", "MASK_", "EOS_", "PAD_")
SURFACE_MARKERS = ("Previous_Bar", "Next_Bar", "Try_To_Include")
SURFACE_START = "Surface"


CORE_EVENT_PREFIXES = (
    "Position_",
    "Tempo_",
    "Program_",
    "TimeSig_",
    "Chord_",
    "Root_",
)

SURFACE_EVENT_PREFIXES = (
    "Position_",
    "Program_",
    "Pitch_",
    "Velocity_",
    "Duration_",
    "PitchDrum_",
)

CORE_EVENT_MARKERS = {
    "Instruments",
    "Chords",
    "Chord",
}

STRUCTURAL_MARKERS = {
    "Core",
    "Surface",
    "Previous_Bar",
    "Next_Bar",
    "Try_To_Include",
}

SPECIAL_TOKENS = {
    "MASK_None",
    "PAD_None",
    "EOS_None",
}


def sorted_vocab(tokens):
    return {token: i for i, token in enumerate(sorted(tokens))}
# end sorted_vocab

def build_component_vocabs(tokenizer):
    all_tokens = set(tokenizer.vocab)

    missing = SPECIAL_TOKENS - all_tokens
    if missing:
        raise ValueError(f"Missing special tokens: {missing}")

    required_markers = (
        set(CORE_EVENT_MARKERS)
        | set(STRUCTURAL_MARKERS)
    )
    missing = required_markers - all_tokens
    if missing:
        raise ValueError(f"Missing structural markers: {missing}")

    core_events = {
        token for token in all_tokens
        if token.startswith(CORE_EVENT_PREFIXES)
    } | CORE_EVENT_MARKERS

    surface_events = {
        token for token in all_tokens
        if token.startswith(SURFACE_EVENT_PREFIXES)
    }

    # Separate encoder vocabularies.
    core_encoder_tokens = (
        core_events | {"MASK_None", "PAD_None"}
    )

    surface_encoder_tokens = (
        surface_events | {"MASK_None", "PAD_None"}
    )

    # Each decoder has one vocabulary for both input and output.
    # Output restrictions will be implemented using allowed-token masks.
    core_decoder_tokens = (
        core_events
        | {"Core", "Surface"}
        | SPECIAL_TOKENS
    )

    surface_decoder_tokens = (
        core_events
        | surface_events
        | STRUCTURAL_MARKERS
        | SPECIAL_TOKENS
    )

    return {
        "core_encoder_vocab": sorted_vocab(
            core_encoder_tokens
        ),
        "surface_encoder_vocab": sorted_vocab(
            surface_encoder_tokens
        ),
        "core_decoder_vocab": sorted_vocab(
            core_decoder_tokens
        ),
        "surface_decoder_vocab": sorted_vocab(
            surface_decoder_tokens
        ),
    }
# end build_component_vocabs

def encode_bar(bar_ids, tokenizer):
    id_to_token = tokenizer.id_to_token
    tokens = [id_to_token[token_id] for token_id in bar_ids]

    try:
        core_start = tokens.index("Core")
        surface_start = tokens.index("Surface")
    except ValueError as exc:
        raise ValueError(
            "Bar must contain Core and Surface markers"
        ) from exc

    if core_start >= surface_start:
        raise ValueError(
            "Core marker must precede Surface marker"
        )

    core_tokens = tokens[core_start + 1:surface_start]

    # Tempo and time signature are represented in the core.
    # EOS is added later when constructing the decoder target.
    surface_tokens = [
        token for token in tokens[surface_start + 1:]
        if not token.startswith(("Tempo_", "TimeSig_"))
        and token != "EOS_None"
    ]

    def encode(token_list, vocab, description):
        missing = [
            token for token in token_list
            if token not in vocab
        ]

        if missing:
            raise ValueError(
                f"Tokens missing from {description}: {missing[:10]}"
            )

        return [vocab[token] for token in token_list]

    # ---------------------------------------------------------
    # Encoder representations
    # ---------------------------------------------------------

    core_ids = encode(
        core_tokens,
        tokenizer.core_encoder_vocab,
        "core_encoder_vocab",
    )

    surface_ids = encode(
        surface_tokens,
        tokenizer.surface_encoder_vocab,
        "surface_encoder_vocab",
    )

    # ---------------------------------------------------------
    # Core decoder representation
    # ---------------------------------------------------------

    core_decoder_event_ids = encode(
        core_tokens,
        tokenizer.core_decoder_vocab,
        "core_decoder_vocab",
    )

    # ---------------------------------------------------------
    # Surface decoder representations
    # ---------------------------------------------------------

    # The current bar's core, including its structural markers,
    # expressed in the surface decoder vocabulary.
    surface_decoder_core_prefix_ids = encode(
        ["Core"] + core_tokens + ["Surface"],
        tokenizer.surface_decoder_vocab,
        "surface_decoder_vocab",
    )

    # Surface events expressed in the surface decoder vocabulary.
    # These will be used both as decoder targets and as teacher-forced
    # decoder inputs, after applying the autoregressive shift.
    surface_decoder_surface_ids = encode(
        surface_tokens,
        tokenizer.surface_decoder_vocab,
        "surface_decoder_vocab",
    )

    return {
        "full_ids": list(bar_ids),

        "core_tokens": core_tokens,
        "surface_tokens": surface_tokens,

        "core_ids": core_ids,
        "surface_ids": surface_ids,

        "core_decoder_event_ids": core_decoder_event_ids,

        "surface_decoder_core_prefix_ids":
            surface_decoder_core_prefix_ids,

        "surface_decoder_surface_ids":
            surface_decoder_surface_ids,
    }
# end encoder_bar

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
    # marker_tokens = [
    #     "Core", "Surface", "Instruments", "Chords",
    #     "Previous_bar", "Next_bar", "Try_to_include",
    # ]
    for token_str in (
        chord_vocab
        + sorted(CORE_MARKERS)
        + sorted(SURFACE_MARKERS)
    ):
        if token_str not in tokenizer.vocab:
            tokenizer.add_to_vocab(token_str)

    vocabs = build_component_vocabs(tokenizer)

    for name, vocab in vocabs.items():
        setattr(tokenizer, name, vocab)

    # ---------------------------------------------------------
    # Padding IDs
    # ---------------------------------------------------------

    tokenizer.core_encoder_pad_id = (
        tokenizer.core_encoder_vocab["PAD_None"]
    )

    tokenizer.surface_encoder_pad_id = (
        tokenizer.surface_encoder_vocab["PAD_None"]
    )

    tokenizer.core_decoder_pad_id = (
        tokenizer.core_decoder_vocab["PAD_None"]
    )

    tokenizer.surface_decoder_pad_id = (
        tokenizer.surface_decoder_vocab["PAD_None"]
    )

    # ---------------------------------------------------------
    # Decoder structural token IDs
    # ---------------------------------------------------------

    tokenizer.core_decoder_start_id = (
        tokenizer.core_decoder_vocab["Core"]
    )

    tokenizer.core_decoder_end_id = (
        tokenizer.core_decoder_vocab["Surface"]
    )

    tokenizer.surface_decoder_previous_bar_id = (
        tokenizer.surface_decoder_vocab["Previous_Bar"]
    )

    tokenizer.surface_decoder_start_id = (
        tokenizer.surface_decoder_vocab["Surface"]
    )

    tokenizer.surface_decoder_eos_id = (
        tokenizer.surface_decoder_vocab["EOS_None"]
    )

    # ---------------------------------------------------------
    # Allowed output token IDs
    # ---------------------------------------------------------

    core_allowed_tokens = (
        {
            token for token in tokenizer.core_decoder_vocab
            if token.startswith(CORE_EVENT_PREFIXES)
        }
        | CORE_EVENT_MARKERS
        | {"Surface"}
    )

    surface_allowed_tokens = (
        {
            token for token in tokenizer.surface_decoder_vocab
            if token.startswith(SURFACE_EVENT_PREFIXES)
        }
        | {"EOS_None"}
    )

    tokenizer.core_decoder_allowed_output_ids = sorted(
        tokenizer.core_decoder_vocab[token]
        for token in core_allowed_tokens
    )

    tokenizer.surface_decoder_allowed_output_ids = sorted(
        tokenizer.surface_decoder_vocab[token]
        for token in surface_allowed_tokens
    )

    # Original tokenizer ID-to-token mapping.
    tokenizer.id_to_token = {
        idx: token
        for token, idx in tokenizer.vocab.items()
    }
    
    return tokenizer
# end build_remi_plus_tokenizer

def make_tokenizer(use_chord_symbols=False):
    return build_remi_plus_tokenizer(beat_res=12, use_chord_symbols=use_chord_symbols)
# end make_tokenizer