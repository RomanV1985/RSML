import torch
import matplotlib.pyplot as plt
import pandas as pd

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "textattack/bert-base-uncased-ag-news"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()


# Посмотреть структуру модели
print(model)
print("\nСловарь меток:", model.config.id2label)

DATASET_NAME = "ag_news"
SPLIT = "test"
N_SAMPLES = 40

dataset = load_dataset(DATASET_NAME, split=SPLIT)

sample_df = dataset.shuffle(seed=42).select(range(N_SAMPLES)).to_pandas()

texts = sample_df["text"].tolist()
true_labels = sample_df["label"].tolist()

print("Примеры истинных меток (числовые):", true_labels[:5])
print("Названия классов:", model.config.id2label)


# Реализуем инференс вручную (без pipeline)
results = []

for text, true_label in zip(texts, true_labels):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits.squeeze()
    logits_list = logits.tolist()

    probs = torch.nn.functional.softmax(logits, dim=-1)
    probs_list = probs.tolist()

    pred_idx = torch.argmax(probs).item()
    pred_label_str = model.config.id2label[pred_idx]
    confidence = probs[pred_idx].item()

    results.append({
        "text": text,
        "true_label": true_label,
        "true_label_str": model.config.id2label[true_label],
        "logits": logits_list,
        "probabilities": probs_list,
        "predicted_label": pred_label_str,
        "confidence": confidence
    })

print("Инференс завершён. Примеров:", len(results))

# Таблица результатов
df = pd.DataFrame(results)
print("Количество результатов:", len(df))
df.head(10)


# Построим график распределения confidence
confidences = df["confidence"].tolist()

plt.figure(figsize=(8, 4))
plt.hist(confidences, bins=10, edgecolor='black', alpha=0.7)
plt.title("Распределение confidence модели")
plt.xlabel("Confidence")
plt.ylabel("Количество текстов")
plt.grid(alpha=0.3)
plt.show()