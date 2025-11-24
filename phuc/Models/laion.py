import torch
from PIL import Image
import open_clip
import requests
import numpy as np
import os
os.environ['HF_HOME'] = '/workspace/competitions/AIC_2024/SIU_Kitty/Ulti/Cache/'


# import sys
# sys.path.append("/workspace/competitions/AIC_2024/SIU_Kitty")

class LAION:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms('ViT-g-14', pretrained='laion2b_s34b_b88K', cache_dir='/workspace/competitions/AIC_2024/SIU_Kitty/Ulti/Cache')
        self.model.eval()  # model in train mode by default, impacts some models with BatchNorm or stochastic depth active
        self.tokenizer = open_clip.get_tokenizer('ViT-g-14')
        self.model.to(self.device)

    def get_image_features(self, image_path : str) -> np.array:
        if (image_path.startswith("http")):
            image = Image.open(requests.get(image_path, stream=True).raw)
        else:
            image = Image.open(image_path)
        inputs = self.preprocess(image).unsqueeze(0).to(self.device)
        with torch.no_grad(), torch.amp.autocast("cuda"):
            image_features = self.model.encode_image(inputs)
            image_features /= image_features.norm(dim=-1, keepdim=True)
        return image_features.cpu().detach().numpy()

    def get_text_features(self, text: str) -> np.array:       
        inputs = self.tokenizer(text).to(self.device)
        with torch.no_grad(), torch.amp.autocast("cuda"):
            text_features = self.model.encode_text(inputs)
            text_features /= text_features.norm(dim=-1, keepdim=True)
        return text_features.cpu().detach().numpy()