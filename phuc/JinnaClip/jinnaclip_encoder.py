import torch
import numpy as np
from PIL import Image
from transformers import AutoModel, AutoTokenizer

class JinaCLIPv2Encoder:
    def __init__(self, model_id="jinaai/jina-clip-v2", dimension=1024):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dimension = dimension

        # Load model JinaCLIP
        self.model = AutoModel.from_pretrained(
            model_id,
            trust_remote_code=True,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        ).to(self.device).eval()

        # Inject tokenizer để fix lỗi thiếu tokenizer trong encode_text
        self.tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base", use_fast=False)
        self.model.tokenizer = self.tokenizer

    def encode_image(self, image_path: str) -> np.ndarray:
        img = Image.open(image_path).convert("RGB")
        with torch.no_grad(), torch.autocast(self.device):
            feats = self.model.encode_image(img, truncate_dim=self.dimension)

        if isinstance(feats, np.ndarray):
            feats = feats / np.linalg.norm(feats)
        else:
            feats = feats / feats.norm(dim=-1, keepdim=True)
            feats = feats.cpu().numpy()
        return feats.squeeze()

    def encode_text(self, text: str) -> np.ndarray:
        # Gọi encode_text đúng chuẩn: nhận list[str]
        with torch.no_grad(), torch.autocast(self.device):
            feats = self.model.encode_text([text], truncate_dim=self.dimension)

        if isinstance(feats, np.ndarray):
            feats = feats / np.linalg.norm(feats)
        else:
            feats = feats / feats.norm(dim=-1, keepdim=True)
            feats = feats.cpu().numpy()
        return feats.squeeze()
