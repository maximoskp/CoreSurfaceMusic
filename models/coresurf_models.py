"""
CoreSurf first-pass model architecture.

Expected encoder inputs:
    core_ids:    [B, bars, core_tokens]
    core_mask:   [B, bars, core_tokens]   True = real token
    surface_ids: [B, bars, surface_tokens]
    surface_mask:[B, bars, surface_tokens]

Expected decoder inputs/labels follow CoreSurfSequenceDataset and
coresurf_collate_fn:
    *_decoder_input_ids:      [B, bars, decoder_tokens]
    *_decoder_attention_mask: [B, bars, decoder_tokens]
    *_decoder_labels:         [B, bars, decoder_tokens]

caption_embeddings are supplied by the external text encoder:
    [B, text_embedding_dim]

The temporal Transformer is bidirectional over [caption, bar_0, ...].
Each bar decoder receives:
  1. its own temporal latent as a continuous prefix input;
  2. the complete temporal sequence through cross-attention;
  3. its token prompt and autoregressive token history.
"""

import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.text_models import TextProjection


def make_padding_mask(lengths_mask: torch.Tensor) -> torch.Tensor:
    """Convert True=valid masks to PyTorch True=padding masks."""
    return ~lengths_mask.bool()


class RelativePositionBias(nn.Module):
    """Learn a shared, signed T5-style bias from bucketed relative distances.

    Short distances receive individual buckets; longer distances are grouped
    logarithmically. The returned [L, L] tensor is added to self-attention
    scores and is shared across attention heads.
    """

    def __init__(self, num_buckets: int = 32, max_distance: int = 128):
        super().__init__()
        max_exact = num_buckets // 4
        if num_buckets < 4 or num_buckets % 2:
            raise ValueError("num_buckets must be an even number of at least 4")
        if max_distance <= max_exact:
            raise ValueError("max_distance must exceed the exact-distance range")

        self.num_buckets = num_buckets
        self.max_distance = max_distance
        self.bias = nn.Embedding(num_buckets, 1)
        nn.init.zeros_(self.bias.weight)

    def forward(self, length: int, device: torch.device) -> torch.Tensor:
        positions = torch.arange(length, device=device)
        relative_position = positions[None, :] - positions[:, None]
        direction_offset = (
            (relative_position > 0).long() * (self.num_buckets // 2)
        )
        distance = relative_position.abs()

        buckets_per_direction = self.num_buckets // 2
        max_exact = buckets_per_direction // 2
        logarithmic_bucket = max_exact + (
            torch.log(
                distance.clamp_min(max_exact).float() / max_exact
            )
            / math.log(self.max_distance / max_exact)
            * (buckets_per_direction - max_exact)
        ).long()
        logarithmic_bucket = logarithmic_bucket.clamp(
            max=buckets_per_direction - 1
        )
        bucket = direction_offset + torch.where(
            distance < max_exact, distance, logarithmic_bucket
        )
        return self.bias(bucket).squeeze(-1)


class ComponentEncoder(nn.Module):
    """
    Transformer encoder for either the core or surface token stream.

    Token IDs are used instead of materialized one-hot vectors. An embedding
    lookup is mathematically equivalent to multiplying one-hot vectors by a
    trainable embedding matrix, but is substantially more memory efficient.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        max_length: int = 1024,
        pad_id: int = 0,
        n_layers: int = 4,
        n_heads: int = 8,
        ff_dim: int = 2048,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_length = max_length
        self.pad_id = pad_id

        self.token_embedding = nn.Embedding(
            vocab_size, d_model, padding_idx=pad_id
        )
        self.relative_position_bias = RelativePositionBias()

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=n_layers, norm=nn.LayerNorm(d_model)
        )
        self.output_norm = nn.LayerNorm(d_model)

        # Used when a bar has no tokens for this component.
        self.empty_bar_embedding = nn.Parameter(torch.zeros(d_model))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            input_ids: [B, T, L]
            attention_mask: [B, T, L], True for real tokens

        Returns:
            pooled: [B, T, d_model]
        """
        if input_ids.ndim != 3:
            raise ValueError("ComponentEncoder expects input_ids [B, T, L]")

        batch_size, num_bars, seq_len = input_ids.shape
        if seq_len > self.max_length:
            print(f"WARNING: Encoder sequence length {seq_len}")
            print(f"exceeds configured maximum {self.max_length}")
            # raise ValueError(
            #     f"Component sequence length {seq_len} exceeds "
            #     f"configured maximum {self.max_length}"
            # )

        if attention_mask is None:
            attention_mask = input_ids.ne(self.pad_id)
        else:
            attention_mask = attention_mask.bool()

        flat_ids = input_ids.reshape(batch_size * num_bars, seq_len)
        valid = attention_mask.reshape(batch_size * num_bars, seq_len)

        # Transformer attention cannot receive an all-masked row. Temporarily
        # unmask position zero for empty rows; their pooled result is replaced
        # by empty_bar_embedding below.
        has_tokens = valid.any(dim=1)
        safe_valid = valid.clone()
        empty_rows = ~has_tokens
        if empty_rows.any():
            safe_valid[empty_rows, 0] = True

        x = self.token_embedding(flat_ids)
        attention_bias = self.relative_position_bias(seq_len, input_ids.device)
        padding_bias = torch.zeros(
            safe_valid.shape, dtype=x.dtype, device=x.device
        )
        padding_bias.masked_fill_(~safe_valid, torch.finfo(x.dtype).min)

        x = self.transformer(
            x,
            mask=attention_bias.to(dtype=x.dtype),
            src_key_padding_mask=padding_bias,
        )
        x = self.output_norm(x)

        weights = valid.unsqueeze(-1).to(x.dtype)
        pooled = (x * weights).sum(dim=1)
        counts = weights.sum(dim=1).clamp_min(1.0)
        pooled = pooled / counts

        pooled = torch.where(
            has_tokens.unsqueeze(-1),
            pooled,
            self.empty_bar_embedding.unsqueeze(0).expand_as(pooled),
        )
        return pooled.reshape(batch_size, num_bars, self.d_model)


class TemporalEncoder(nn.Module):
    """
    Bidirectional bar-level Transformer.

    Position zero is the projected global text latent. Remaining positions
    correspond to bars. The core and surface pathways have separate adapters;
    surface contribution starts deliberately smaller but remains trainable.
    """

    def __init__(
        self,
        d_model: int = 512,
        max_bars: int = 16,
        n_layers: int = 8,
        n_heads: int = 8,
        ff_dim: int = 2048,
        dropout: float = 0.1,
        initial_surface_scale: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_bars = max_bars

        self.text_adapter = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.core_adapter = nn.Linear(d_model, d_model)
        self.surface_adapter = nn.Linear(d_model, d_model)
        self.surface_scale = nn.Parameter(
            torch.tensor(float(initial_surface_scale))
        )
        # Distinct representations for a component deliberately hidden at a bar.
        self.missing_core = nn.Parameter(torch.zeros(d_model))
        self.missing_surface = nn.Parameter(torch.zeros(d_model))

        self.bar_norm = nn.LayerNorm(d_model)
        # Absolute positions are retained at the bar level: unlike variable
        # token prompts, bars have a meaningful global order in the piece.
        self.position_embedding = nn.Embedding(max_bars + 1, d_model)
        self.input_dropout = nn.Dropout(dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=n_layers, norm=nn.LayerNorm(d_model)
        )

    def forward(
        self,
        text_latents: torch.Tensor,
        core_latents: torch.Tensor,
        surface_latents: torch.Tensor,
        bar_mask: Optional[torch.Tensor] = None,
        core_visible_mask: Optional[torch.Tensor] = None,
        surface_visible_mask: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            text_latents:    [B, 512]
            core_latents:    [B, T, 512]
            surface_latents: [B, T, 512]
            bar_mask:        [B, T], True for real bars

        Returns:
            temporal: [B, 1 + T, 512]
            temporal_mask: [B, 1 + T], True for valid positions
        """
        if text_latents.ndim != 2:
            raise ValueError("text_latents must have shape [B, D]")
        if core_latents.shape != surface_latents.shape:
            raise ValueError("Core and surface latent shapes must match")

        batch_size, num_bars, _ = core_latents.shape
        if num_bars > self.max_bars:
            raise ValueError(
                f"Number of bars {num_bars} exceeds max_bars={self.max_bars}"
            )

        if bar_mask is None:
            bar_mask = torch.ones(
                batch_size, num_bars,
                dtype=torch.bool,
                device=core_latents.device,
            )
        else:
            bar_mask = bar_mask.bool()

        if core_visible_mask is None:
            core_visible_mask = bar_mask
        else:
            core_visible_mask = core_visible_mask.bool() & bar_mask
        if surface_visible_mask is None:
            surface_visible_mask = bar_mask
        else:
            surface_visible_mask = surface_visible_mask.bool() & bar_mask

        core_latents = torch.where(
            core_visible_mask.unsqueeze(-1),
            core_latents,
            self.missing_core.view(1, 1, -1),
        )
        surface_latents = torch.where(
            surface_visible_mask.unsqueeze(-1),
            surface_latents,
            self.missing_surface.view(1, 1, -1),
        )

        text = self.text_adapter(text_latents).unsqueeze(1)
        bars = (
            self.core_adapter(core_latents)
            + self.surface_scale * self.surface_adapter(surface_latents)
        )
        bars = self.bar_norm(bars)

        x = torch.cat([text, bars], dim=1)
        positions = torch.arange(1 + num_bars, device=x.device)
        x = self.input_dropout(x + self.position_embedding(positions)[None])

        temporal_mask = torch.cat(
            [
                torch.ones(batch_size, 1, dtype=torch.bool, device=x.device),
                bar_mask,
            ],
            dim=1,
        )
        x = self.transformer(
            x,
            src_key_padding_mask=~temporal_mask,
        )
        return x, temporal_mask


class ConditionalAutoregressiveDecoder(nn.Module):
    """
    Causal Transformer decoder with:
      - a continuous latent prefix at decoder position zero;
      - bucketed relative-position bias in causal self-attention;
      - cross-attention to the full temporal sequence;
      - optional output-vocabulary restriction.

    There are no learned absolute token-position embeddings. Consequently,
    the same local/relative structure can be used with prompts of different
    lengths and with different inpainting prefix layouts.

    Decoder input IDs are the shifted inputs produced by
    datasetUtils.make_decoder_sequences. The returned logits align with
    those input IDs; the continuous latent prefix has no output-logit slot.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        max_length: int = 1024,
        n_layers: int = 6,
        n_heads: int = 8,
        ff_dim: int = 2048,
        dropout: float = 0.1,
        pad_id: int = 0,
        allowed_output_ids: Optional[Sequence[int]] = None,
        eos_id: Optional[int] = None,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_length = max_length
        self.pad_id = pad_id
        self.eos_id = eos_id

        self.token_embedding = nn.Embedding(
            vocab_size, d_model, padding_idx=pad_id
        )
        # Decoder token positions are represented by a T5-style bucketed
        # relative attention bias, not learned absolute position embeddings.
        self.relative_position_bias = RelativePositionBias()
        self.input_norm = nn.LayerNorm(d_model)

        layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerDecoder(
            layer, num_layers=n_layers, norm=nn.LayerNorm(d_model)
        )
        self.output_head = nn.Linear(d_model, vocab_size)

        if allowed_output_ids is None:
            allowed = torch.arange(vocab_size, dtype=torch.long)
        else:
            allowed = torch.as_tensor(
                list(allowed_output_ids), dtype=torch.long
            )
            if allowed.numel() == 0:
                raise ValueError("allowed_output_ids cannot be empty")
            if allowed.min() < 0 or allowed.max() >= vocab_size:
                raise ValueError("An allowed output ID is outside the vocabulary")

        allowed_mask = torch.zeros(vocab_size, dtype=torch.bool)
        allowed_mask[allowed] = True
        self.register_buffer("allowed_output_mask", allowed_mask)

    def forward(
        self,
        latent: torch.Tensor,
        input_ids: torch.Tensor,
        temporal_memory: torch.Tensor,
        temporal_mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            latent:          [N, 512] continuous per-bar latent
            input_ids:       [N, L] shifted token inputs
            temporal_memory:[N, S, 512] temporal encoder outputs
            temporal_mask:   [N, S] True for valid memory positions
            attention_mask:  [N, L] True for real decoder input tokens
            labels:          [N, L], -100 at positions ignored by loss

        Returns:
            dict with logits [N, L, vocab_size] and optional scalar loss.
        """
        if input_ids.ndim != 2:
            raise ValueError("Decoder input_ids must have shape [N, L]")

        batch_size, seq_len = input_ids.shape
        if seq_len > self.max_length:
            print(f"WARNING: Decoder sequence length {seq_len}")
            print(f"exceeds configured maximum {self.max_length}")
            # raise ValueError(
            #     f"Decoder input length {seq_len} exceeds max_length={self.max_length}"
            # )

        if attention_mask is None:
            attention_mask = input_ids.ne(self.pad_id)
        else:
            attention_mask = attention_mask.bool()

        if temporal_mask is not None:
            memory_padding_mask = ~temporal_mask.bool()
        else:
            memory_padding_mask = None

        token_x = self.token_embedding(input_ids)
        latent_x = latent.unsqueeze(1)
        x = torch.cat([latent_x, token_x], dim=1)

        # No absolute position vectors are added. Relative distances enter
        # decoder self-attention as an additive attention bias below.
        x = self.input_norm(x)

        # Position zero is the continuous latent prefix and is always valid.
        tgt_valid = torch.cat(
            [
                torch.ones(
                    batch_size, 1, dtype=torch.bool, device=input_ids.device
                ),
                attention_mask,
            ],
            dim=1,
        )
        # PyTorch expects the attention mask and target key-padding mask to
        # have matching types. Keep both additive floating-point masks.
        tgt_padding_mask = torch.zeros(
            tgt_valid.shape, dtype=x.dtype, device=x.device
        )
        tgt_padding_mask.masked_fill_(
            ~tgt_valid, torch.finfo(x.dtype).min
        )

        # Relative bias is defined over the actual token sequence. The
        # continuous latent prefix receives a neutral (zero) bias to every
        # position, so its relation to a token does not depend on prompt
        # length or on an arbitrary token-distance convention.
        token_bias = self.relative_position_bias(seq_len, input_ids.device)
        attention_bias = torch.zeros(
            seq_len + 1, seq_len + 1, dtype=x.dtype, device=x.device
        )
        attention_bias[1:, 1:] = token_bias.to(dtype=x.dtype)

        # Apply causality to the additive relative-position bias. The latent
        # prefix remains visible to all token positions; future tokens do not.
        causal_mask = torch.triu(
            torch.ones(
                seq_len + 1, seq_len + 1,
                dtype=torch.bool,
                device=input_ids.device,
            ),
            diagonal=1,
        )
        attention_bias.masked_fill_(
            causal_mask, torch.finfo(x.dtype).min
        )

        hidden = self.transformer(
            tgt=x,
            memory=temporal_memory,
            tgt_mask=attention_bias,
            tgt_key_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=memory_padding_mask,
        )

        # Discard the latent-prefix state; each remaining state predicts
        # the next token after the corresponding input token.
        logits = self.output_head(hidden[:, 1:, :])
        logits = logits.masked_fill(
            ~self.allowed_output_mask.view(1, 1, -1),
            torch.finfo(logits.dtype).min,
        )

        result = {"logits": logits}
        if labels is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                labels.reshape(-1),
                ignore_index=-100,
            )
            result["loss"] = loss
        return result

    @torch.no_grad()
    def generate(
        self,
        latent: torch.Tensor,
        prefix_ids: torch.Tensor,
        temporal_memory: torch.Tensor,
        temporal_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 128,
        eos_id: Optional[int] = None,
        temperature: float = 1.0,
        do_sample: bool = False,
    ) -> torch.Tensor:
        """Simple batched autoregressive generation for equal-length prompts."""
        if temperature <= 0:
            raise ValueError("temperature must be positive")

        eos_id = self.eos_id if eos_id is None else eos_id
        generated = prefix_ids
        attention_mask = torch.ones_like(prefix_ids, dtype=torch.bool)
        finished = torch.zeros(
            prefix_ids.size(0), dtype=torch.bool, device=prefix_ids.device
        )

        for _ in range(max_new_tokens):
            if generated.size(1) >= self.max_length:
                break

            output = self.forward(
                latent=latent,
                input_ids=generated,
                temporal_memory=temporal_memory,
                temporal_mask=temporal_mask,
                attention_mask=attention_mask,
            )
            next_logits = output["logits"][:, -1, :] / temperature

            if do_sample:
                probabilities = torch.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)
            else:
                next_token = next_logits.argmax(dim=-1, keepdim=True)

            if eos_id is not None:
                pad_fill = torch.full_like(next_token, self.pad_id)
                next_token = torch.where(
                    finished.unsqueeze(1), pad_fill, next_token
                )

            generated = torch.cat([generated, next_token], dim=1)
            newly_finished = (
                next_token.squeeze(1).eq(eos_id)
                if eos_id is not None
                else torch.zeros_like(finished)
            )
            finished = finished | newly_finished

            attention_mask = torch.cat(
                [
                    attention_mask,
                    (~finished | newly_finished).unsqueeze(1),
                ],
                dim=1,
            )
            if eos_id is not None and finished.all():
                break

        return generated


class CoreSurfModel(nn.Module):
    """Top-level model joining text projection, encoders, temporal encoder, decoders."""

    def __init__(
        self,
        core_encoder_vocab_size: int,
        surface_encoder_vocab_size: int,
        core_decoder_vocab_size: int,
        surface_decoder_vocab_size: int,
        core_encoder_pad_id: int,
        surface_encoder_pad_id: int,
        core_decoder_pad_id: int,
        surface_decoder_pad_id: int,
        core_decoder_allowed_output_ids: Sequence[int],
        surface_decoder_allowed_output_ids: Sequence[int],
        surface_decoder_eos_id: int,
        text_embedding_dim: int = 384,
        d_model: int = 512,
        max_bars: int = 16,
        core_encoder_max_length: int = 64,
        surface_encoder_max_length: int = 512,
        core_decoder_max_length: int = 64,
        surface_decoder_max_length: int = 1024,
        encoder_layers: int = 4,
        temporal_layers: int = 8,
        decoder_layers: int = 6,
        n_heads: int = 8,
        ff_dim: int = 2048,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model

        self.core_encoder = ComponentEncoder(
            vocab_size=core_encoder_vocab_size,
            d_model=d_model,
            max_length=core_encoder_max_length,
            pad_id=core_encoder_pad_id,
            n_layers=encoder_layers,
            n_heads=n_heads,
            ff_dim=ff_dim,
            dropout=dropout,
        )
        self.surface_encoder = ComponentEncoder(
            vocab_size=surface_encoder_vocab_size,
            d_model=d_model,
            max_length=surface_encoder_max_length,
            pad_id=surface_encoder_pad_id,
            n_layers=encoder_layers,
            n_heads=n_heads,
            ff_dim=ff_dim,
            dropout=dropout,
        )
        self.temporal_encoder = TemporalEncoder(
            d_model=d_model,
            max_bars=max_bars,
            n_layers=temporal_layers,
            n_heads=n_heads,
            ff_dim=ff_dim,
            dropout=dropout,
        )

        self.core_decoder = ConditionalAutoregressiveDecoder(
            vocab_size=core_decoder_vocab_size,
            d_model=d_model,
            max_length=core_decoder_max_length,
            n_layers=decoder_layers,
            n_heads=n_heads,
            ff_dim=ff_dim,
            dropout=dropout,
            pad_id=core_decoder_pad_id,
            allowed_output_ids=core_decoder_allowed_output_ids,
        )
        self.surface_decoder = ConditionalAutoregressiveDecoder(
            vocab_size=surface_decoder_vocab_size,
            d_model=d_model,
            max_length=surface_decoder_max_length,
            n_layers=decoder_layers,
            n_heads=n_heads,
            ff_dim=ff_dim,
            dropout=dropout,
            pad_id=surface_decoder_pad_id,
            allowed_output_ids=surface_decoder_allowed_output_ids,
            eos_id=surface_decoder_eos_id,
        )
        self.text_projection = TextProjection(
            input_dim=text_embedding_dim,
            output_dim=d_model,
        )

    def encode_components(
        self,
        text_latents: torch.Tensor,
        core_ids: torch.Tensor,
        core_mask: torch.Tensor,
        surface_ids: torch.Tensor,
        surface_mask: torch.Tensor,
    ):
        """Encode each bar's core and surface streams once."""
        core_latents = self.core_encoder(core_ids, core_mask)
        surface_latents = self.surface_encoder(surface_ids, surface_mask)
        return core_latents, surface_latents

    def encode(
        self,
        text_latents: torch.Tensor,
        core_ids: torch.Tensor,
        core_mask: torch.Tensor,
        surface_ids: torch.Tensor,
        surface_mask: torch.Tensor,
        bar_mask: Optional[torch.Tensor] = None,
        core_visible_mask: Optional[torch.Tensor] = None,
        surface_visible_mask: Optional[torch.Tensor] = None,
    ):
        core_latents, surface_latents = self.encode_components(
            text_latents, core_ids, core_mask, surface_ids, surface_mask
        )
        temporal, temporal_mask = self.temporal_encoder(
            text_latents=text_latents,
            core_latents=core_latents,
            surface_latents=surface_latents,
            bar_mask=bar_mask,
            core_visible_mask=core_visible_mask,
            surface_visible_mask=surface_visible_mask,
        )
        return {
            "core_latents": core_latents,
            "surface_latents": surface_latents,
            "temporal": temporal,
            "temporal_mask": temporal_mask,
        }

    def _decode_component(
        self,
        decoder: ConditionalAutoregressiveDecoder,
        decoder_input_ids: torch.Tensor,
        decoder_attention_mask: torch.Tensor,
        decoder_labels: Optional[torch.Tensor],
        temporal: torch.Tensor,
        temporal_mask: torch.Tensor,
    ):
        batch_size, num_bars, seq_len = decoder_input_ids.shape
        if num_bars + 1 != temporal.size(1):
            raise ValueError("Decoder bars and temporal bars do not match")

        # Use the same piece-level temporal memory for each bar decoder.
        memory = temporal[:, None, :, :].expand(
            batch_size, num_bars, temporal.size(1), self.d_model
        ).reshape(batch_size * num_bars, temporal.size(1), self.d_model)

        memory_mask = temporal_mask[:, None, :].expand(
            batch_size, num_bars, temporal_mask.size(1)
        ).reshape(batch_size * num_bars, temporal_mask.size(1))

        # The text token is position zero; bar t is temporal position t+1.
        per_bar_latent = temporal[:, 1:, :].reshape(
            batch_size * num_bars, self.d_model
        )

        ids = decoder_input_ids.reshape(batch_size * num_bars, seq_len)
        attn = decoder_attention_mask.reshape(batch_size * num_bars, seq_len)
        labels = (
            decoder_labels.reshape(batch_size * num_bars, seq_len)
            if decoder_labels is not None
            else None
        )

        output = decoder(
            latent=per_bar_latent,
            input_ids=ids,
            temporal_memory=memory,
            temporal_mask=memory_mask,
            attention_mask=attn,
            labels=labels,
        )

        output["logits"] = output["logits"].reshape(
            batch_size, num_bars, seq_len, -1
        )
        if "loss" in output:
            output["loss"] = output["loss"]
        return output

    def forward(
        self,
        caption_embeddings: torch.Tensor,
        batch: dict,
        decode_core: bool = True,
        decode_surface: bool = True,
        core_context_masks: Optional[tuple] = None,
        surface_context_masks: Optional[tuple] = None,
    ):
        """
        Run one or both decoding tasks.

        Each context-mask tuple is (core_visible_mask, surface_visible_mask),
        with shape [B, bars]. A False value replaces that component's pooled
        representation with a learned missing-component vector before temporal
        encoding.

        For core prediction, hide BOTH components at target bars to prevent
        leaking the target core (or its downstream surface realization).
        For surface prediction, normally keep core visible and hide surface.
        Labels for bars not selected as prediction targets should be -100.

        If a context-mask tuple is omitted, both streams are treated as visible
        at every real bar. That mode is useful for conditional experiments,
        but is not leakage-free self-reconstruction training.
        """
        text_latents = self.text_projection(caption_embeddings)
        core_latents, surface_latents = self.encode_components(
            text_latents=text_latents,
            core_ids=batch["core_ids"],
            core_mask=batch["core_mask"],
            surface_ids=batch["surface_ids"],
            surface_mask=batch["surface_mask"],
        )
        bar_mask = batch.get("bar_mask")

        result = {
            "core_latents": core_latents,
            "surface_latents": surface_latents,
        }
        losses = []

        if decode_core:
            if core_context_masks is None:
                core_visible, surface_visible = None, None
            else:
                core_visible, surface_visible = core_context_masks
            core_temporal, core_temporal_mask = self.temporal_encoder(
                text_latents, core_latents, surface_latents,
                bar_mask=bar_mask,
                core_visible_mask=core_visible,
                surface_visible_mask=surface_visible,
            )
            core_out = self._decode_component(
                decoder=self.core_decoder,
                decoder_input_ids=batch["core_decoder_input_ids"],
                decoder_attention_mask=batch["core_decoder_attention_mask"],
                decoder_labels=batch.get("core_decoder_labels"),
                temporal=core_temporal,
                temporal_mask=core_temporal_mask,
            )
            result["core"] = core_out
            result["core_temporal"] = core_temporal
            if "loss" in core_out:
                result["core_loss"] = core_out["loss"]
                losses.append(core_out["loss"])

        if decode_surface:
            if surface_context_masks is None:
                core_visible, surface_visible = None, None
            else:
                core_visible, surface_visible = surface_context_masks
            surface_temporal, surface_temporal_mask = self.temporal_encoder(
                text_latents, core_latents, surface_latents,
                bar_mask=bar_mask,
                core_visible_mask=core_visible,
                surface_visible_mask=surface_visible,
            )
            surface_out = self._decode_component(
                decoder=self.surface_decoder,
                decoder_input_ids=batch["surface_decoder_input_ids"],
                decoder_attention_mask=batch["surface_decoder_attention_mask"],
                decoder_labels=batch.get("surface_decoder_labels"),
                temporal=surface_temporal,
                temporal_mask=surface_temporal_mask,
            )
            result["surface"] = surface_out
            result["surface_temporal"] = surface_temporal
            if "loss" in surface_out:
                result["surface_loss"] = surface_out["loss"]
                losses.append(surface_out["loss"])

        if losses:
            result["loss"] = torch.stack(losses).sum()

        return result


def build_coresurf_model(tokenizer, **kwargs) -> CoreSurfModel:
    """Convenience constructor using the vocabularies/IDs from REMIPlusTokenizer."""
    return CoreSurfModel(
        core_encoder_vocab_size=len(tokenizer.core_encoder_vocab),
        surface_encoder_vocab_size=len(tokenizer.surface_encoder_vocab),
        core_decoder_vocab_size=len(tokenizer.core_decoder_vocab),
        surface_decoder_vocab_size=len(tokenizer.surface_decoder_vocab),
        core_encoder_pad_id=tokenizer.core_encoder_pad_id,
        surface_encoder_pad_id=tokenizer.surface_encoder_pad_id,
        core_decoder_pad_id=tokenizer.core_decoder_pad_id,
        surface_decoder_pad_id=tokenizer.surface_decoder_pad_id,
        core_decoder_allowed_output_ids=(
            tokenizer.core_decoder_allowed_output_ids
        ),
        surface_decoder_allowed_output_ids=(
            tokenizer.surface_decoder_allowed_output_ids
        ),
        surface_decoder_eos_id=tokenizer.surface_decoder_eos_id,
        **kwargs,
    )
