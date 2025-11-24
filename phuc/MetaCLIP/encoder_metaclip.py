import torch
import numpy as np
from PIL import Image
from transformers import AutoProcessor, AutoModel

class MetaCLIP_Encoder:
    def __init__(self, model_id="facebook/metaclip-h14-fullcc2.5b", device=None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16).to(self.device)
        self.model.eval()

    def encode_image(self, image_path):
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            img_feat = self.model.get_image_features(**inputs)
        return img_feat[0].cpu().numpy()

    def encode_text(self, text):
        inputs = self.processor(text=[text], return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            txt_feat = self.model.get_text_features(**inputs)
        return txt_feat[0].cpu().numpy()
