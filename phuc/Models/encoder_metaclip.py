import torch
import numpy as np
from PIL import Image
from transformers import AutoProcessor, AutoModel

class MetaCLIP_Encoder:
    """
    - `get_image_features(image_path)`: Trả về vector đặc trưng ảnh đã chuẩn hóa.
    - `get_text_features(text)`: Trả về vector đặc trưng văn bản đã chuẩn hóa.
    - Sử dụng cùng không gian embedding cho image và text.
    """
    def __init__(self, model_id="facebook/metaclip-h14-fullcc2.5b", device=None, cache_dir='/workspace/competitions/AIC_2025/SIU_ChillOut/Util/Cache/models--facebook--metaclip-h14-fullcc2.5b'):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(model_id, cache_dir=cache_dir)
        self.model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16, cache_dir=cache_dir).to(self.device)
        self.model.eval()

    def get_image_features(self, image_path):
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            img_feat = self.model.get_image_features(**inputs)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)  # normalize
        return img_feat.squeeze(0).cpu().numpy()

    def get_text_features(self, text):
        inputs = self.processor(text=[text], return_tensors="pt", padding=True, truncation=True).to(self.device)
        with torch.no_grad():
            txt_feat = self.model.get_text_features(**inputs)
            txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)  # normalize
        return txt_feat.squeeze(0).cpu().numpy()
