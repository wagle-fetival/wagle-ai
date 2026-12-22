import os

from transformers import AutoModelForSequenceClassification, AutoTokenizer

name = os.getenv("MODEL_NAME", "smilegate-ai/kor_unsmile")
AutoTokenizer.from_pretrained(name)
AutoModelForSequenceClassification.from_pretrained(name)
print("downloaded", name)
