import torch
import timm
import numpy as np
from PIL import Image
from torchvision import transforms
from transformers import AutoModel, AutoTokenizer

class BEiTBertEncoder:
    """
    BEiTBertEncoder sử dụng:
    - BEiTv2 từ `timm` để mã hóa ảnh
    - XLM-Roberta để mã hóa văn bản
    """

    def __init__(self,
                 image_model_id="beitv2_large_patch16_224.in1k_ft_in22k",
                 text_model_id="xlm-roberta-large",
                 dimension=1024):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.dimension = dimension

        # Image encoder (timm)
        self.image_model = timm.create_model(
            model_name=image_model_id,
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

        # Text encoder (transformers)
        self.text_tokenizer = AutoTokenizer.from_pretrained(text_model_id)
        self.text_model = AutoModel.from_pretrained(
            text_model_id,
            torch_dtype=self.dtype
        ).to(self.device).eval()

    def get_image_features(self, image_path: str) -> np.ndarray:
        image = Image.open(image_path).convert("RGB")
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            if self.device.type == "cuda":
                with torch.cuda.amp.autocast():
                    feats = self.image_model(image_tensor)
            else:
                feats = self.image_model(image_tensor)

            #feats = feats / feats.norm(dim=-1, keepdim=True)


        return feats.cpu().numpy().squeeze()

    def get_text_features(self, text: str) -> np.ndarray:
        inputs = self.text_tokenizer(text, return_tensors="pt", padding=True, truncation=True).to(self.device)

        with torch.no_grad():
            if self.device.type == "cuda":
                with torch.cuda.amp.autocast():
                    outputs = self.text_model(**inputs)
            else:
                outputs = self.text_model(**inputs)

            feats = outputs.last_hidden_state[:, 0]  # CLS token
            #feats = feats / feats.norm(dim=-1, keepdim=True)

        return feats.cpu().numpy().squeeze()
