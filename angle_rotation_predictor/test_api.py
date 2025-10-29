import requests
import pandas as pd
from PIL import Image
import io
import base64
import numpy as np
from sklearn.metrics import (
    f1_score,
    roc_auc_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    accuracy_score,
    roc_curve,
    auc
)

test = pd.read_csv("./test/labels.csv")
test_sample = test.head(100)

def process_img(img_path):
    img = Image.open(img_path).convert("RGB")
    buffered = io.BytesIO()
    img.save(buffered, format="JPEG")
    img_bytes = buffered.getvalue()
    img_base64 = base64.b64encode(img_bytes).decode("utf-8")
    return img_base64

base_path = './test/images/'
samples = [{"data": process_img(base_path + sample["filename"]), "label": sample["label"]} for _, sample in test_sample.iterrows()]

def test_api(data):
    """
    Функція для тестування нашого ML API.
    Відправляє POST-запит з даними на локальний сервер.
    """

    url = "http://localhost:5000/predict"

    test_data = {
        "image": data
    }

    print(f"▶️  Відправляю запит на {url}...")

    try:
        response = requests.post(url, json=test_data)

        response.raise_for_status()

        result = response.json()
        # print("✅ Сервер відповів успішно!")
        # print(f"   - Отриманий прогноз: {result}")
        return result

    except requests.exceptions.ConnectionError:
        print("❌ ERROR: Failed to connect to the server.")
        print("   - Assure, that your server is up.")

    except requests.exceptions.HTTPError as e:
        print(f"❌ ERROR: Server returned {e.response.status_code}")
        print(f"   - Error message: {e.response.text}")

    except Exception as e:
        print(f"❌ Unknown error: {e}")
    return None

df = []
if __name__ == "__main__":
    for sample in samples:
        df.append({"actual": sample['label'], "predicted": test_api(sample['data'])['predicted']})
df = pd.DataFrame(df)

def calculate_metrics(true, pred_classes, dataset_part_name):
    """
    Computes key classification metrics: roc_auc, f1, precision, recall, accuracy, and confusion matrix.
    Inputs:
        true: true class labels
        pred_probas: predicted probabilities for each class
        dataset_part_name: dataset split name (e.g., "train" or "val") to name column in DataFrame
    Returns: DataFrame of metrics and confusion matrix
    """

    f1 = f1_score(true, pred_classes, average="weighted")
    precision_metric = precision_score(true, pred_classes, average="weighted")
    recall_metric = recall_score(true, pred_classes, average="weighted")
    accuracy = accuracy_score(true, pred_classes)
    confusion_matrix_ = confusion_matrix(true, pred_classes)
    return pd.DataFrame({dataset_part_name: [f1, precision_metric, recall_metric, accuracy]},
                         index=["f1_score", "precision", "recall", "accuracy"]), confusion_matrix_


test_metrics, test_confM = calculate_metrics(df["actual"], df["predicted"], "train")
print(test_metrics)