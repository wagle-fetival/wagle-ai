import logging
import os
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

log = logging.getLogger("wagle-ai")

MODEL_NAME = os.getenv("MODEL_NAME", "smilegate-ai/kor_unsmile")
THRESHOLD = float(os.getenv("MODEL_THRESHOLD", "0.5"))
MAX_LENGTH = 300
CLEAN_LABEL = "clean"

torch.set_num_threads(int(os.getenv("TORCH_THREADS", "2")))


class Classifier:
    def __init__(self, model_name: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        self.labels = self.model.config.id2label

    def scores(self, text: str) -> dict[str, float]:
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH)
        with torch.no_grad():
            logits = self.model(**inputs).logits[0]
        probs = torch.sigmoid(logits).tolist()
        return {self.labels[i]: round(p, 4) for i, p in enumerate(probs)}


classifier: Classifier | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global classifier
    if os.getenv("SKIP_MODEL_LOAD") != "1":
        classifier = Classifier(MODEL_NAME)
        log.info("모델 로드 완료: %s", MODEL_NAME)
    yield


app = FastAPI(title="wagle-ai", lifespan=lifespan)


class ModerateRequest(BaseModel):
    text: str


class ModerateResponse(BaseModel):
    blocked: bool
    word: str | None = None
    label: str | None = None
    score: float | None = None


def judge(text: str, scores: dict[str, float]) -> ModerateResponse:
    bad = {label: score for label, score in scores.items() if label != CLEAN_LABEL}
    if not bad:
        return ModerateResponse(blocked=False)
    label, score = max(bad.items(), key=lambda item: item[1])
    if score < THRESHOLD:
        return ModerateResponse(blocked=False, label=label, score=score)
    return ModerateResponse(blocked=True, word=f"[{label}] {text}"[:100], label=label, score=score)


@app.get("/health")
def health():
    return {"status": "ok", "model": classifier is not None, "model_name": MODEL_NAME, "threshold": THRESHOLD}


@app.post("/moderate", response_model=ModerateResponse)
def moderate(request: ModerateRequest):
    text = request.text.strip()
    if not text or classifier is None:
        return ModerateResponse(blocked=False)
    try:
        return judge(text, classifier.scores(text))
    except Exception as e:
        log.warning("모델 추론 실패, 통과 처리: %s", e)
        return ModerateResponse(blocked=False)
