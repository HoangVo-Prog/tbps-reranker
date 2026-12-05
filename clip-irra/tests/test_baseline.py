import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch import nn
import torch.nn.functional as F
from model.build import CLIPIRRA


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.image_projection = nn.Parameter(torch.eye(3))
        self.text_projection = nn.Parameter(torch.eye(3))
        self.token_embedding = nn.Embedding(8, 3)

    def encode_image(self, image):
        return image @ self.image_projection

    def encode_text(self, text):
        return self.token_embedding(text) @ self.text_projection

    def forward(self, image, text):
        return self.encode_image(image), self.encode_text(text)


class BaselineTests(unittest.TestCase):
    def test_global_features_loss_and_gradients(self):
        torch.manual_seed(1)
        args = SimpleNamespace(pretrain_choice="ViT-B/16", img_size=(384, 128),
                               stride_size=16, temperature=0.02, loss_names="itc")
        with patch("model.build.build_CLIP_from_openai_pretrained",
                   return_value=(TinyEncoder(), {"embed_dim": 3})):
            model = CLIPIRRA(args)
        batch = {"images": torch.randn(2, 4, 3),
                 "caption_ids": torch.tensor([[1, 7, 0], [1, 3, 7]]),
                 "pids": torch.tensor([0, 0])}
        i, t = model.base_model(batch["images"], batch["caption_ids"])
        i, t = i[:, 0, :], t[torch.arange(2), batch["caption_ids"].argmax(-1)]
        torch.testing.assert_close(model.encode_image(batch["images"]), i)
        torch.testing.assert_close(model.encode_text(batch["caption_ids"]), t)
        out = model(batch)
        self.assertEqual(set(out), {"itc_loss", "temperature"})
        torch.testing.assert_close(out["temperature"], torch.tensor(0.02))
        logits = 50 * F.normalize(i) @ F.normalize(t).T
        labels = torch.arange(2)
        expected = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
        torch.testing.assert_close(out["itc_loss"], expected)
        out["itc_loss"].backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))
        self.assertTrue(all(k.startswith("base_model.") for k in model.state_dict()))
        self.assertFalse(model.logit_scale.requires_grad)
        self.assertEqual(set(dict(model.named_children())), {"base_model"})

    def test_reject_auxiliary_objectives(self):
        with self.assertRaises(ValueError):
            CLIPIRRA(SimpleNamespace(loss_names="itc+sdm"))


if __name__ == "__main__":
    unittest.main()
