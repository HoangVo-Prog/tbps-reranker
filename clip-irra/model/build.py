import torch
from torch import nn
from . import objectives
from .clip_model import build_CLIP_from_openai_pretrained, convert_weights


class CLIPIRRA(nn.Module):
    """CLIP dual encoder with the original ITC-only retrieval objective."""

    def __init__(self, args, num_classes=11003):
        super().__init__()
        if getattr(args, "loss_names", "itc") != "itc":
            raise ValueError("CLIP-IRRA supports only ITC loss.")
        self.args = args
        self.base_model, base_cfg = build_CLIP_from_openai_pretrained(
            args.pretrain_choice, args.img_size, args.stride_size)
        self.embed_dim = base_cfg["embed_dim"]
        # Fixed temperature; preserve original checkpoint parameter keys.
        self.register_buffer("logit_scale", torch.ones([]) / args.temperature,
                             persistent=False)

    @staticmethod
    def _image_global(features):
        return features[:, 0, :].float()

    @staticmethod
    def _text_global(features, text):
        rows = torch.arange(features.shape[0], device=features.device)
        return features[rows, text.argmax(dim=-1)].float()

    def encode_image(self, image):
        return self._image_global(self.base_model.encode_image(image))

    def encode_text(self, text):
        return self._text_global(self.base_model.encode_text(text), text)

    def forward(self, batch):
        images, caption_ids = batch["images"], batch["caption_ids"]
        image_feats, text_feats = self.base_model(images, caption_ids)
        return {
            "temperature": 1 / self.logit_scale,
            "itc_loss": objectives.compute_itc(
                self._image_global(image_feats),
                self._text_global(text_feats, caption_ids), self.logit_scale),
        }


def build_model(args, num_classes=11003):
    model = CLIPIRRA(args, num_classes)
    convert_weights(model)
    return model
