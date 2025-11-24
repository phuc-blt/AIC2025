import torch
import timm
import numpy as np
from PIL import Image
from torchvision import transforms
from transformers import AutoTokenizer, AutoModel

class BEiT3Encoder:
    """
    Mã hóa ảnh bằng BEiT và văn bản bằng BERT.
    Hai đầu ra được chuẩn hóa (normalize) để đưa vào không gian embedding chung.
    """

    def __init__(self,
                 image_model_id="beit_base_patch16_224",
                 text_model_id="bert-base-uncased"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load image model (BEiT)
        self.image_model = timm.create_model(
            image_model_id,
            pretrained=True,
            num_classes=0
        ).to(self.device).eval()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=self.image_model.default_cfg['mean'],
                std=self.image_model.default_cfg['std']
            )
        ])

        # Load text model (BERT)
        self.tokenizer = AutoTokenizer.from_pretrained(text_model_id)
        self.text_model = AutoModel.from_pretrained(text_model_id).to(self.device).eval()

    def get_image_features(self, image_path: str) -> np.ndarray:
        image = Image.open(image_path).convert("RGB")
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            feats = self.image_model(image_tensor)
            feats = feats / feats.norm(dim=-1, keepdim=True)

        return feats.cpu().numpy().squeeze()

    def get_text_features(self, text: str) -> np.ndarray:
        inputs = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True).to(self.device)

        with torch.no_grad():
            outputs = self.text_model(**inputs)
            feats = outputs.last_hidden_state[:, 0]  # CLS token
            feats = feats / feats.norm(dim=-1, keepdim=True)

        return feats.cpu().numpy().squeeze()
