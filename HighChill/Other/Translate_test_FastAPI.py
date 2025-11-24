import uvicorn
from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# === Khởi tạo FastAPI ===
app = FastAPI(title="NLLB Translation API")

# CORS config
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# === NLLB Model Loading (1 lần duy nhất) ===
class NLLBTranslator:
    def __init__(self):
        self.model_name = "facebook/nllb-200-distilled-600M"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        self.source_lang = "vie_Latn"
        self.target_lang = "eng_Latn"

    def translate(self, text: str) -> str:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )
        inputs["forced_bos_token_id"] = self.tokenizer.lang_code_to_id[self.target_lang]
        outputs = self.model.generate(**inputs, max_length=256)
        translated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return translated_text

translator = NLLBTranslator()

# === Route /translate ===
@app.get("/translate")
async def translate(text: str = Query(..., description="Text in Vietnamese")):
    try:
        translated = translator.translate(text)
        return {
            "success": True,
            "translated_text": translated
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Translation failed: {str(e)}")

# === Chạy server ===
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8600)
