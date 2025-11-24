import torch
from PIL import Image
import numpy as np
import requests
from transformers import AutoModel

class JinaCLIPV2Encoder:
    """
    - get_image_features(image_path_or_url, truncate_dim=None): trả về vector ảnh đã chuẩn hoá (L2).
    - get_text_features(text, truncate_dim=None, task='retrieval.document'): trả về embedding text đã chuẩn hoá.
      Gợi ý: dùng task='retrieval.query' cho truy vấn, 'retrieval.document' cho corpus.
    """
    def __init__(self, model_name="jinaai/jina-clip-v2", device=None, cache_dir='/workspace/competitions/AIC_2025/SIU_ChillOut/Util/Cache'):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # trust_remote_code để dùng encode_text/encode_image có sẵn của Jina CLIP v2
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True, cache_dir=cache_dir)
        self.model = self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def _load_image(image_path_or_url):
        if isinstance(image_path_or_url, Image.Image):
            return image_path_or_url.convert("RGB")
        if str(image_path_or_url).startswith("http"):
            return Image.open(requests.get(image_path_or_url, stream=True).raw).convert("RGB")
        return Image.open(image_path_or_url).convert("RGB")

    def get_image_features(self, image_path_or_url, truncate_dim=None) -> np.ndarray:
        image = self._load_image(image_path_or_url)
        # Model mặc định ở bf16 trên CUDA; autocast giúp nhanh & tiết kiệm VRAM
        dtype = torch.bfloat16 if (self.device == "cuda") else None
        cm = torch.autocast(device_type='cuda', dtype=dtype) if dtype else torch.no_grad()
        with torch.no_grad():
            with (cm if dtype else torch.no_grad()):
                # encode_image chấp nhận PIL.Image, đường dẫn, URL, list...
                emb = self.model.encode_image(image, truncate_dim=truncate_dim)
                # Đảm bảo dạng torch.Tensor
                if not isinstance(emb, torch.Tensor):
                    emb = torch.tensor(emb)
                emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb.detach().cpu().numpy()

    def get_text_features(self, text: str, truncate_dim=None) -> np.ndarray:
        dtype = torch.bfloat16 if (self.device == "cuda") else None
        cm = torch.autocast(device_type='cuda', dtype=dtype) if dtype else torch.no_grad()
        with torch.no_grad():
            with (cm if dtype else torch.no_grad()):
                # encode_text nhận string hoặc list[str]
                emb = self.model.encode_text(text, truncate_dim=truncate_dim)
                if not isinstance(emb, torch.Tensor):
                    emb = torch.tensor(emb)
                emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb.detach().cpu().numpy()
