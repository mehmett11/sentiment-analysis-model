import os
import sys
from typing import Optional, List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
from bs4 import BeautifulSoup
import re
import nltk
from nltk.corpus import stopwords
from fastapi.responses import FileResponse

# Dosya yollarını betik konumuna göre çöz
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "sentiment_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")

app = FastAPI(title="Emotion Analysis API", version="1.0.0")

# Global nesneler
model = None
vectorizer = None
_stopwords_cache = None

# 0/1/2 -> negative/neutral/positive etiket eşlemesi
LABEL_MAP = {
	0: "negative",
	1: "neutral",
	2: "positive",
}

def _ensure_stopwords_downloaded() -> None:
	try:
		stopwords.words("english")
	except LookupError:
		nltk.download("stopwords")

def _get_stopwords_set():
	global _stopwords_cache
	if _stopwords_cache is None:
		_ensure_stopwords_downloaded()
		_stopwords_cache = set(stopwords.words("english"))
	return _stopwords_cache

def clean_text(review: str) -> str:
	# Eğitimdeki temizlik ile aynı olacak şekilde uygula
	review = BeautifulSoup(str(review), "html.parser").get_text()
	review = re.sub("[^a-zA-Z]", " ", review)
	review = review.lower().split()
	swords = _get_stopwords_set()
	review = [w for w in review if w not in swords]
	return " ".join(review)

def _map_label(label_value) -> str:
	try:
		key = int(label_value)
		return LABEL_MAP.get(key, str(label_value))
	except (ValueError, TypeError):
		return str(label_value)

class PredictRequest(BaseModel):
	text: str

class PredictBatchRequest(BaseModel):
	texts: List[str]

class PredictResponse(BaseModel):
	label: str
	probability: Optional[float] = None

class PredictBatchResponse(BaseModel):
	labels: List[str]
	probabilities: Optional[List[float]] = None

def _load_artifacts() -> None:
	global model, vectorizer

	if not os.path.exists(MODEL_PATH):
		raise FileNotFoundError(f"Model dosyası bulunamadı: {MODEL_PATH}")
	model = joblib.load(MODEL_PATH)

	# vectorizer opsiyonel: ayrı dosya varsa yükleriz, yoksa Pipeline içindedir diye varsayabiliriz
	if os.path.exists(VECTORIZER_PATH):
		vectorizer = joblib.load(VECTORIZER_PATH)
	else:
		vectorizer = None

	if not hasattr(model, "predict"):
		raise ValueError("Yüklenen model 'predict' metoduna sahip değil.")

@app.on_event("startup")
def _on_startup():
	_load_artifacts()

@app.get("/health")
def health():
	return {"status": "ok"}

def _prepare_features_texts(texts: List[str]):
	# Boş/None kontrolü + eğitimle aynı temizlik
	prepared_texts = []
	for t in texts:
		if t is None:
			t = ""
		t = t.strip()
		t = clean_text(t)
		prepared_texts.append(t)

	if vectorizer is not None:
		return vectorizer.transform(prepared_texts)
	# Model bir Pipeline ise metni doğrudan alabilir
	return prepared_texts

def _predict_single(text: str) -> PredictResponse:
	X = _prepare_features_texts([text])
	y_pred = model.predict(X)
	label = _map_label(y_pred[0])

	prob: Optional[float] = None
	if hasattr(model, "predict_proba"):
		proba = model.predict_proba(X)
		# Tahmin edilen sınıfın olasılığı
		pred_idx = np.argmax(proba[0])
		prob = float(proba[0][pred_idx])

	return PredictResponse(label=label, probability=prob)

def _predict_batch(texts: List[str]) -> PredictBatchResponse:
	X = _prepare_features_texts(texts)
	y_pred = model.predict(X)
	labels = [_map_label(l) for l in y_pred]

	probs: Optional[List[float]] = None
	if hasattr(model, "predict_proba"):
		proba = model.predict_proba(X)
		pred_indices = np.argmax(proba, axis=1)
		probs = [float(proba[i][idx]) for i, idx in enumerate(pred_indices)]

	return PredictBatchResponse(labels=labels, probabilities=probs)

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
	if not req.text or not req.text.strip():
		raise HTTPException(status_code=400, detail="Metin boş olamaz.")
	return _predict_single(req.text)

@app.post("/predict-batch", response_model=PredictBatchResponse)
def predict_batch(req: PredictBatchRequest):
	if not req.texts or len(req.texts) == 0:
		raise HTTPException(status_code=400, detail="texts listesi boş olamaz.")
	return _predict_batch(req.texts)

@app.get("/", response_class=FileResponse)
def index():
	index_path = os.path.join(BASE_DIR, "templates", "index.html")
	if not os.path.exists(index_path):
		raise HTTPException(status_code=404, detail="index.html bulunamadı.")
	return FileResponse(index_path, media_type="text/html")

# Lokal geliştirme için
if __name__ == "__main__":
	import uvicorn
	uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)