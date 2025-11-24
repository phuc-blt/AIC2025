from transformers import CLIPTokenizer, CLIPImageProcessor, CLIPProcessor, AutoModel
from PIL import Image
import torch
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
class DFN5B:
    """_summary_
    - encode_image: Nhận ảnh đầu vào, xử lý bằng image processor của CLIP (resize 378px), trả về vector đặc trưng.
    - encode_text: Nhận văn bản đầu vào, tokenize và sinh vector embedding cùng không gian với ảnh.
    - Mô hình sử dụng chuẩn CLIPProcessor của HuggingFace, đầu ra đã được L2-normalize sẵn.
    """

    def __init__(self, model_id="apple/DFN5B-CLIP-ViT-H-14", device=None, cache_dir='/workspace/competitions/AIC_2025/SIU_ChillOut/Util/Cache'):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_id = model_id

        self.tokenizer = CLIPTokenizer.from_pretrained(model_id)
        self.image_processor = CLIPImageProcessor.from_pretrained(
            "openai/clip-vit-large-patch14", size={"shortest_edge": 378}
        )
        self.processor = CLIPProcessor(tokenizer=self.tokenizer, image_processor=self.image_processor, cache_dir=cache_dir)

        self.model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16).to(self.device)
        self.model.eval()

    def get_image_features(self, image_path: str):
        image = Image.open(image_path).convert("RGB")
        inputs = self.image_processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model.get_image_features(**inputs)
        return outputs[0].cpu().numpy()

    def get_text_features(self, text: str):
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model.get_text_features(**inputs)
        return outputs[0].cpu().numpy()
        with torch.no_grad():
            outputs = self.model.get_image_features(**inputs)
        return outputs[0].cpu().numpy()

