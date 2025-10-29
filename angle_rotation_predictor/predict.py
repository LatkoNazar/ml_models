# img = Image.open(img_path).convert("RGB")
# img_bytes = io.BytesIO().getvalue()
# img_base64 = base64.b64encode(img_bytes).decode("utf-8")

# ML & DL
from model import NNModel
from torchvision import transforms
import torch

# FastAPI
from pydantic import BaseModel
from fastapi import APIRouter, FastAPI
from fastapi.responses import JSONResponse
from fastapi import HTTPException
import uvicorn
import gunicorn

# Image processing
from PIL import Image

# Progress tracker
from tqdm import tqdm

# Encoding & Decoding
import base64
import io


class ByteImg(BaseModel):
    image: str

# App init
app = FastAPI()
router = APIRouter()


CLASSES = [0, 90, 180, 270]
transformation = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Model loading
model = NNModel(num_classes=4)

device = torch.device('cpu')
model.load_state_dict(torch.load("./models/NN_better_rotation_weights.pth", map_location=device))
model.to(device)
model.eval()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: ByteImg):
    try:
        img_base64_decoded = base64.b64decode(payload.image)
        img = Image.open(io.BytesIO(img_base64_decoded)).convert("RGB")
        transformed_img = transformation(img).unsqueeze(0).to(device)
    except Exception as e:
        return HTTPException(status_code=400, detail=f"Invalid image data: {e}")

    with torch.no_grad():
        out = model(transformed_img)
        pred_class_idx = out.argmax(dim=1).item()
        class_pred = CLASSES[pred_class_idx]

    return JSONResponse({
        'predicted': class_pred
    })


if __name__ == "__main__":
    uvicorn.run("predict:app", host="localhost", port=5000, reload=True)