import torch, numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

class LongCLIPEncoder:
    def __init__(self, model_id="zer0int/LongCLIP-GmP-ViT-L-14", cache_dir='/workspace/competitions/AIC_2025/SIU_ChillOut/Util/Cache'):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = CLIPProcessor.from_pretrained(model_id, padding="max_length", max_length=248, cache_dir=cache_dir)
        self.model = CLIPModel.from_pretrained(model_id, torch_dtype=torch.float16).to(self.device).eval()

    def get_image_features(self, img_path: str) -> np.ndarray:
        img = Image.open(img_path).convert("RGB")
        inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        with torch.no_grad(), torch.cuda.amp.autocast():
            feat = self.model.get_image_features(**inputs)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.cpu().numpy().squeeze()

    def get_text_features(self, text: str) -> np.ndarray:
        inputs = self.processor(text=[text], return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad(), torch.cuda.amp.autocast():
            feat = self.model.get_text_features(**inputs)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.cpu().numpy().squeeze()
