import torch
from PIL import Image
from transformers import (
    CLIPModel,
    CLIPImageProcessor,
    CLIPTokenizer,
    AutoModel,
)
import requests

class LLM2CLIPEncoder:
    def __init__(self,
                 model_name="microsoft/LLM2CLIP-Openai-L-14-336",
                 clip_name="openai/clip-vit-large-patch14-336",
                 cache_dir='/workspace/competitions/AIC_2025/SIU_ChillOut/Util/Cache',
                 device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Processors phù hợp với CLIP
        self.image_processor = CLIPImageProcessor.from_pretrained(
            clip_name,
            cache_dir=cache_dir
        )
        self.tokenizer = CLIPTokenizer.from_pretrained(
            clip_name,
            cache_dir=cache_dir
        )

        # Load model LLM2CLIP ở float16 trên GPU
        self.model = CLIPModel.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            trust_remote_code=True,
            cache_dir=cache_dir
        ).to(self.device).eval()

    def get_image_features(self, image_path_or_url):
        if str(image_path_or_url).startswith("http"):
            image = Image.open(requests.get(image_path_or_url, stream=True).raw).convert("RGB")
        else:
            image = Image.open(image_path_or_url).convert("RGB")

        inputs = self.image_processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device, dtype=torch.float16)

        with torch.no_grad():
            feats = self.model.get_image_features(pixel_values=pixel_values)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.float().cpu().numpy()

    def get_text_features(self, text: str):
        tok = self.tokenizer([text], padding=True, truncation=True, return_tensors="pt")
        tok = {k: v.to(self.device) for k, v in tok.items()}

        with torch.no_grad():
            feats = self.model.get_text_features(**tok)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.float().cpu().numpy()
