import torch
from PIL import Image
import numpy as np
from transformers import AutoProcessor, AutoModel
import requests

class EvaCLIPEncoder:
    """
    - `get_image_features(image_path)`: Nhận đường dẫn ảnh và trả về vector đặc trưng đã chuẩn hóa.
    - `get_text_features(text)`: Nhận chuỗi văn bản và trả về embedding vector tương ứng.
    """
    def __init__(self, model_name="laion/CLIP-ViT-bigG-14-laion2B-39B-b160k", device=None, cache_dir='/workspace/competitions/AIC_2025/SIU_ChillOut/Util/Cache'):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(model_name, cache_dir=cache_dir, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True).to(self.device)
        self.model.eval()

    def get_image_features(self, image_path: str) -> np.ndarray:
        if image_path.startswith("http"):
            image = Image.open(requests.get(image_path, stream=True).raw).convert("RGB")
        else:
            image = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad(), torch.amp.autocast(device_type='cuda' if self.device == 'cuda' else 'cpu'):
            image_features = self.model.get_image_features(**inputs)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        return image_features.cpu().numpy()

    def get_text_features(self, text: str) -> np.ndarray:
        inputs = self.processor(text=[text], return_tensors="pt", padding=True, truncation=True).to(self.device)
        with torch.no_grad(), torch.amp.autocast(device_type='cuda' if self.device == 'cuda' else 'cpu'):
            text_features = self.model.get_text_features(**inputs)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return text_features.cpu().numpy()
