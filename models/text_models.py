import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoTokenizer, AutoModel


class CLaMP3TextEncoder(nn.Module):

    def __init__(
        self,
        model_name="FacebookAI/xlm-roberta-base",
        checkpoint_path=None,
        freeze=True,
    ):
        super().__init__()

        # Pretrained XLM-R backbone
        self.text_model = AutoModel.from_pretrained(
            model_name
        )

        hidden_size = self.text_model.config.hidden_size

        # CLaMP 3 trained projection
        self.text_proj = nn.Linear(
            hidden_size,
            768,
        )

        # Load the trained CLaMP 3 text components
        if checkpoint_path is not None:

            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )

            # Support either a direct state dict or a
            # checkpoint containing a nested state dict.
            if "model" in checkpoint:
                state_dict = checkpoint["model"]
            elif "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]
            else:
                state_dict = checkpoint

            # Handle distributed-training prefixes.
            state_dict = {
                k.removeprefix("module."): v
                for k, v in state_dict.items()
            }

            text_model_weights = {
                k[len("text_model."):]: v
                for k, v in state_dict.items()
                if k.startswith("text_model.")
            }

            text_proj_weights = {
                k[len("text_proj."):]: v
                for k, v in state_dict.items()
                if k.startswith("text_proj.")
            }

            if not text_model_weights or not text_proj_weights:
                raise RuntimeError(
                    "Could not find text_model/text_proj "
                    "weights in the checkpoint."
                )

            self.text_model.load_state_dict(
                text_model_weights,
                strict=True,
            )

            self.text_proj.load_state_dict(
                text_proj_weights,
                strict=True,
            )

        self.freeze = freeze

        if freeze:
            for param in self.parameters():
                param.requires_grad = False

            self.eval()

    def train(self, mode=True):
        super().train(mode)

        if self.freeze:
            self.text_model.eval()
            self.text_proj.eval()

        return self

    def forward(
        self,
        input_ids,
        attention_mask,
    ):

        if self.freeze:
            with torch.no_grad():
                hidden_states = self.text_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                ).last_hidden_state
        else:
            hidden_states = self.text_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            ).last_hidden_state

        # Attention-mask-aware mean pooling
        mask = attention_mask.unsqueeze(-1).to(
            hidden_states.dtype
        )

        pooled = (
            (hidden_states * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1)
        )

        # CLaMP 3 learned projection
        embeddings = self.text_proj(pooled)

        return embeddings
# end CLaMP3TextEncoder

class CaptionConditioning(nn.Module):

    def __init__(
        self,
        input_dim=768,
        output_dim=256,
    ):
        super().__init__()

        self.projection = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.GELU(),
            nn.LayerNorm(output_dim),
        )

    def forward(self, x):
        return self.projection(x)
# end CaptionConditioning

'''
HOW TO USE

caption_conditioning = CaptionConditioning(
    input_dim=768,
    output_dim=256,
).to(device)


caption_embeddings = caption_encoder(
    caption_input_ids,
    caption_attention_mask,
)

caption_condition = caption_conditioning(
    caption_embeddings
)

# Shape: (B, 256)

'''

class E5TextEncoder:

    def __init__(
        self,
        model_name="intfloat/multilingual-e5-small",
        device=None,
    ):
        self.device = device or 'cpu'

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)

        self.model.to(self.device)
        self.model.eval()

        self.embedding_dim = 384
    # end init

    @torch.inference_mode()
    def encode(self, texts):

        texts = ["query: " + text for text in texts]

        batch = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(self.device)

        output = self.model(**batch)

        hidden = output.last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)

        embeddings = (
            (hidden * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1)
        )

        return F.normalize(embeddings, p=2, dim=-1)
    # end encode
# end E5TextEncoder


class TextProjection(nn.Module):

    def __init__(self, input_dim=384, output_dim=512, device=None):
        super().__init__()

        self.device = device or 'cpu'

        self.projection = nn.Sequential(
            nn.Linear(input_dim, output_dim, device=self.device),
            nn.LayerNorm(output_dim, device=self.device)
        )
    # end init

    def forward(self, embeddings):
        return self.projection(embeddings)
    # end forward
# end TextProjection