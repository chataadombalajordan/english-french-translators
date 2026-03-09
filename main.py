from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import MarianMTModel, MarianTokenizer
import torch

# ===============================
# DEVICE
# ===============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ===============================
# FASTAPI APP
# ===============================
app = FastAPI(
    title="English–French Translator API",
    description="FastAPI backend for mobile & web translator app",
    version="1.0.0"
)

# ===============================
# CORS (required for Flutter Web)
# ===============================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===============================
# ROOT ROUTE
# ===============================
@app.get("/")
def home():
    return {
        "status": "✅ API is running",
        "routes": ["/translate", "/docs"]
    }

# ===============================
# LOAD MODELS FROM HUGGINGFACE
# ===============================
print("⏳ Loading EN → FR model...")
en2fr_tokenizer = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-fr")
en2fr_model = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-fr").to(device)
print("✅ EN → FR loaded")

print("⏳ Loading FR → EN model...")
fr2en_tokenizer = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-fr-en")
fr2en_model = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-fr-en").to(device)
print("✅ FR → EN loaded")

# ===============================
# REQUEST BODY
# ===============================
class TranslationRequest(BaseModel):
    text: str
    direction: str  # en2fr | fr2en

# ===============================
# TRANSLATION ENDPOINT
# ===============================
@app.post("/translate")
def translate(req: TranslationRequest):
    if req.direction == "en2fr":
        inputs = en2fr_tokenizer(req.text, return_tensors="pt", padding=True).to(device)
        outputs = en2fr_model.generate(**inputs, max_length=128)
        return {"translation": en2fr_tokenizer.decode(outputs[0], skip_special_tokens=True)}

    if req.direction == "fr2en":
        inputs = fr2en_tokenizer(req.text, return_tensors="pt", padding=True).to(device)
        outputs = fr2en_model.generate(**inputs, max_length=128)
        return {"translation": fr2en_tokenizer.decode(outputs[0], skip_special_tokens=True)}

    return {"error": "Invalid direction"}
