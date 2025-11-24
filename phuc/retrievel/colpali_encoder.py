from transformers import SiglipVisionModel, SiglipImageProcessor, AutoModel, AutoTokenizer
import torch
import numpy as np
from PIL import Image

class ColPaliEncoder:
    def __init__(self, 
                 vision_model_id="google/siglip-base-patch16-224", 
                 text_model_id="google/paligemma-3b-pt-224",
                 device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        # ✅ Vision encoder: chỉ dùng model ảnh (không dùng AutoModel)
        self.vision_processor = SiglipImageProcessor.from_pretrained(vision_model_id)
        self.vision_model = SiglipVisionModel.from_pretrained(
            vision_model_id,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
        ).to(self.device)
        
        # ✅ Text encoder: dùng PaliGemma
        self.tokenizer = AutoTokenizer.from_pretrained(text_model_id)
        self.text_model = AutoModel.from_pretrained(
            text_model_id,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            trust_remote_code=True
        ).to(self.device)

        self.vision_model.eval()
        self.text_model.eval()

    def encode_image(self, image_path: str) -> np.ndarray:
        image = Image.open(image_path).convert("RGB")
        inputs = self.vision_processor(images=image, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.vision_model(**inputs)
            image_emb = outputs.last_hidden_state[:, 0, :]  # CLS token

        return image_emb.cpu().numpy().squeeze(0)

    def encode_text(self, text: str) -> np.ndarray:
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.text_model(**inputs)
            text_emb = outputs.last_hidden_state[:, 0, :]  # CLS token

        return text_emb.cpu().numpy().squeeze(0)
