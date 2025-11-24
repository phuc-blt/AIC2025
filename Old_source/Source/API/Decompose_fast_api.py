from transformers import T5Tokenizer, T5ForConditionalGeneration
from fastapi import FastAPI, Request
import uvicorn

app = FastAPI()

def load_model(model_name="t5-large", cache_dir="/workspace/competitions/AIC_2024/SIU_Kitty/Ulti/Cache/t5-large", device="cuda") -> tuple:
    tokenizer = T5Tokenizer.from_pretrained(model_name, cache_dir=cache_dir)
    model = T5ForConditionalGeneration.from_pretrained(model_name, cache_dir=cache_dir).to(device)
    return model, tokenizer

def summarize_text(model, tokenizer, text, device="cuda") -> str:
    input_text = "summarize: " + text
    inputs = tokenizer.encode(input_text, return_tensors="pt", max_length=1024, truncation=True).to(device)
    summary_ids = model.generate(inputs, max_length=100, length_penalty=2.0, num_beams=4, early_stopping=True)
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return summary

model_sum, tokenizer = load_model()

@app.get('/decompose')
async def decompose_get(transtext: str = None):
    if transtext is None:
        return {"error": "No text provided"}
    summary = summarize_text(model_sum, tokenizer, transtext)
    return {"summary": summary}

@app.post('/decompose')
async def decompose_post(request: Request):
    data = await request.json()
    transtext = data.get('transtext', None)
    if transtext is None:
        return {"error": "No text provided"}
    summary = summarize_text(model_sum, tokenizer, transtext)
    return {"summary": summary}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8391)