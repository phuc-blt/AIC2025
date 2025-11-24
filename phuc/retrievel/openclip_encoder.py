import torch
import numpy as np
from PIL import Image
import open_clip
import requests


class OpenCLIPG14Encoder:
    """_summary_
    - `get_image_features(image_path)`: Nhận ảnh từ local hoặc URL và trả về vector đặc trưng chuẩn hóa.
    - `get_text_features(text)`: Nhận chuỗi văn bản và mã hóa thành embedding cùng không gian với ảnh.

    """
    def __init__(self):
        print("Loading CLIP: ViT-g-14 - laion2B_s34B_b88K", cache_dir='/workspace/competitions/AIC_2025/SIU_ChillOut/Util/Cache')
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name='ViT-g-14',
            pretrained='laion2b_s34b_b88k'
        )
        self.model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer('ViT-g-14')

    def get_image_features(self, image_path: str) -> np.ndarray:
        if image_path.startswith("http"):
            image = Image.open(requests.get(image_path, stream=True).raw).convert("RGB")
        else:
            image = Image.open(image_path).convert("RGB")

        inputs = self.preprocess(image).unsqueeze(0).to(self.device)
        with torch.no_grad(), torch.amp.autocast(device_type="cuda"):
            image_features = self.model.encode_image(inputs)
            image_features /= image_features.norm(dim=-1, keepdim=True)
        return image_features.cpu().numpy().squeeze()

    def get_text_features(self, text: str) -> np.ndarray:
        inputs = self.tokenizer([text]).to(self.device)
        with torch.no_grad(), torch.amp.autocast(device_type="cuda"):
            text_features = self.model.encode_text(inputs)
            text_features /= text_features.norm(dim=-1, keepdim=True)
        return text_features.cpu().numpy().squeeze()
