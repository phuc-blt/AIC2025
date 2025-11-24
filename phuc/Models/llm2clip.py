import io
import requests
import torch
import numpy as np
from PIL import Image
from contextlib import nullcontext

from transformers import AutoModel, AutoConfig, AutoTokenizer, CLIPImageProcessor
from llm2vec import LLM2Vec


class LLM2CLIP:
    """
    API tương tự lớp LAION:
      - get_image_features(image_path: str) -> np.ndarray [1, D]
      - get_text_features(text: str | list[str]) -> np.ndarray [N, D]
    Dữ liệu trả về đã L2-normalize và nằm trên CPU (numpy).
    """

    def __init__(
        self,
        llm_model_name: str = "microsoft/LLM2CLIP-Llama-3-8B-Instruct-CC-Finetuned",
        clip_head_name: str = "microsoft/LLM2CLIP-Openai-L-14-336",
        clip_processor_name: str = "openai/clip-vit-large-patch14-336",
        cache_dir="/workspace/competitions/AIC_2024/SIU_Kitty/Ulti/Cache",
        pooling_mode: str = "mean",
        max_length: int = 512,
        doc_max_length: int = 512,
        trust_remote_code: bool = True,
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.has_cuda = torch.cuda.is_available()
        # Ưu tiên bf16 nếu GPU hỗ trợ, sau đó fp16; CPU dùng fp32
        if self.has_cuda:
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.dtype = torch.float32

        # Processor cho ảnh (chuẩn CLIP)
        self.processor = CLIPImageProcessor.from_pretrained(
            clip_processor_name,
            cache_dir=cache_dir
        )

        # CLIP head dùng chung cho ảnh & text
        self.clip_head = AutoModel.from_pretrained(
            clip_head_name,
            torch_dtype=self.dtype,
            trust_remote_code=trust_remote_code,
            cache_dir=cache_dir
        ).to(self.device).eval()

        # LLM + tokenizer cho LLM2Vec
        config = AutoConfig.from_pretrained(
            llm_model_name,
            trust_remote_code=trust_remote_code,
            cache_dir=cache_dir
        )
        self.llm = AutoModel.from_pretrained(
            llm_model_name,
            torch_dtype=self.dtype,
            config=config,
            trust_remote_code=trust_remote_code,
            cache_dir=cache_dir
        ).to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(llm_model_name, cache_dir=cache_dir)
        # Workaround cần cho LLM2Vec
        self.llm.config._name_or_path = "meta-llama/Meta-Llama-3-8B-Instruct"

        # Khởi tạo LLM2Vec một lần
        self.l2v = LLM2Vec(
            self.llm,
            self.tokenizer,
            pooling_mode=pooling_mode,
            max_length=max_length,
            doc_max_length=doc_max_length
        )

    def _autocast_ctx(self):
        return torch.cuda.amp.autocast(dtype=self.dtype) if self.has_cuda else nullcontext()

    @torch.inference_mode()
    def get_image_features(self, image_path: str) -> np.ndarray:
        """
        Giống LAION.get_image_features:
        - image_path có thể là URL (http/https) hoặc đường dẫn file
        - Trả về np.ndarray shape [1, D], đã L2-normalize (CPU)
        """
        if image_path.startswith("http"):
            resp = requests.get(image_path, stream=True)
            resp.raise_for_status()
            image = Image.open(io.BytesIO(resp.content)).convert("RGB")
        else:
            image = Image.open(image_path).convert("RGB")

        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.to(self.device)

        with self._autocast_ctx():
            feats = self.clip_head.get_image_features(pixel_values)
            feats = feats / feats.norm(dim=-1, keepdim=True)

        return feats.detach().cpu().numpy()  # [1, D]

    @torch.inference_mode()
    def get_text_features(self, text) -> np.ndarray:
        """
        Giống LAION.get_text_features:
        - `text` có thể là chuỗi hoặc list[str]
        - Trả về np.ndarray shape [N, D], đã L2-normalize (CPU)
        """
        if isinstance(text, str):
            texts = [text]
        else:
            texts = list(text)

        # LLM2Vec -> latent text embedding cho LLM2CLIP head
        text_emb = self.l2v.encode(texts, convert_to_tensor=True).to(self.device)
        if self.has_cuda and text_emb.dtype != self.dtype:
            text_emb = text_emb.to(self.dtype)

        with self._autocast_ctx():
            # Một số phiên bản head có khác tên tham số
            try:
                txt_feats = self.clip_head.get_text_features(text_emb)
            except TypeError:
                try:
                    txt_feats = self.clip_head.get_text_features(input_features=text_emb)
                except TypeError:
                    txt_feats = self.clip_head.get_text_features(text_embeddings=text_emb)

            txt_feats = txt_feats / txt_feats.norm(dim=-1, keepdim=True)

        return txt_feats.detach().cpu().numpy()  # [N, D]
