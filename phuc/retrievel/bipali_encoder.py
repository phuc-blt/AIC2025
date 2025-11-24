import torch
import numpy as np
from PIL import Image
from transformers import AutoModel, AutoTokenizer, AutoProcessor, SiglipImageProcessor

class BiPaliEncoder:
    """
    BiPaliEncoder sử dụng mô hình `vidore/colpaligemma-3b-mix-448-base` để mã hóa ảnh và văn bản
    vào cùng một không gian embedding.
    """

    def __init__(self, model_id="vidore/colpaligemma-3b-mix-448-base", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.image_processor = SiglipImageProcessor.from_pretrained(
            model_id, 
            do_resize=True   # ✅ Resize để tránh lỗi vượt quá vị trí embedding
        )
        self.processor = AutoProcessor.from_pretrained(model_id)

        self.model = AutoModel.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            trust_remote_code=True
        ).to(self.device)
        self.model.eval()

        self.patch_size = 14  # Theo kiến trúc ViT

    def encode_image(self, image_path: str) -> np.ndarray:
        image = Image.open(image_path).convert("RGB")

        # ✅ Processor sẽ resize ảnh về kích thước phù hợp (vd: 378x378)
        pixel_values = self.image_processor(image, return_tensors="pt")["pixel_values"].to(self.device)

        # Tính số patch ảnh (phụ thuộc vào kích thước sau resize)
        _, _, H, W = pixel_values.shape
        num_image_patches = (H // self.patch_size) * (W // self.patch_size)

        # Tạo văn bản giả chứa các token <image>
        dummy_text = " ".join(["<image>"] * num_image_patches)
        inputs = self.tokenizer(dummy_text, return_tensors="pt").to(self.device)

        with torch.no_grad(), torch.amp.autocast(device_type="cuda" if self.device == "cuda" else "cpu"):
            outputs = self.model(
                input_ids=inputs["input_ids"],
                pixel_values=pixel_values,
                output_hidden_states=True
            )

            # Lấy embedding từ hidden layer cuối
            hidden = outputs.hidden_states[-1]  # [1, seq_len, dim]
            image_emb = hidden.squeeze(0).cpu().numpy()

        return image_emb

    def encode_text(self, text: str) -> np.ndarray:
        # Tạo ảnh giả để sinh input pixel_values (mục đích chỉ để giữ đúng số patch)
        dummy_image = Image.fromarray(np.zeros((378, 378, 3), dtype=np.uint8))  # ✅ dùng đúng kích thước resize
        pixel_values = self.image_processor(dummy_image, return_tensors="pt")["pixel_values"].to(self.device)

        # Tính số patch tương ứng
        _, _, H, W = pixel_values.shape
        num_image_patches = (H // self.patch_size) * (W // self.patch_size)

        # Ghép prompt: <image> * N + văn bản thật
        prompt = " ".join(["<image>"] * num_image_patches) + " " + text
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad(), torch.amp.autocast(device_type="cuda" if self.device == "cuda" else "cpu"):
            outputs = self.model(
                input_ids=inputs["input_ids"],
                pixel_values=pixel_values,
                output_hidden_states=True
            )

            hidden = outputs.hidden_states[-1]
            text_emb = hidden.squeeze(0).cpu().numpy()

        return text_emb
