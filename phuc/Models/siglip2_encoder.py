import torch
import numpy as np
from PIL import Image
from transformers import AutoProcessor, AutoModel

class SigLIP2Encoder:
    """_summary_
    - `encode_image(image_path)`: Mã hóa ảnh thành vector đặc trưng đã chuẩn hóa (L2 norm).
    - `encode_text(text)`: Mã hóa văn bản thành vector embedding cùng không gian với ảnh.
    """
    def __init__(self, model_id="google/siglip-so400m-patch14-384",cache_dir='/workspace/competitions/AIC_2025/SIU_ChillOut/Util/Cache'):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.processor = AutoProcessor.from_pretrained(model_id,cache_dir=cache_dir)
        self.model = AutoModel.from_pretrained(model_id).to(self.device).eval()

    def get_image_features(self, image_path: str) -> np.ndarray:
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.get_image_features(**inputs)
            feats = outputs / outputs.norm(dim=-1, keepdim=True)

        return feats.cpu().numpy().squeeze()

    def get_text_features(self, text: str) -> np.ndarray:
        inputs = self.processor(text=[text], return_tensors="pt", padding=True).to(self.device)

        with torch.no_grad():
            outputs = self.model.get_text_features(**inputs)
            feats = outputs / outputs.norm(dim=-1, keepdim=True)

        return feats.cpu().numpy().squeeze()
