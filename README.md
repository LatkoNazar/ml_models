# Image rotation prediction with PyTorch and FastAPI

Which way is an image oriented? The [angle rotation predictor](angle_rotation_predictor/) uses ResNet-18 to classify an image as **0°, 90°, 180° or 270°**. The API returns an angle in degrees. It leaves the original image unchanged.

## Run the API locally

From the repository root, use a Python environment with PyTorch and torchvision installed.

```sh
cd angle_rotation_predictor
python -m pip install -r requirements.txt
python predict.py
```

The service loads the [trained weights](angle_rotation_predictor/models/NN_better_rotation_weights.pth) on CPU. On first launch, torchvision may also download the ImageNet weights used to initialize ResNet-18.

Open [the interactive API docs](http://localhost:5000/docs) or check `GET /health`. To classify a local image, send its Base64 content in the `image` field of `POST /predict`.

```python
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen

image = base64.b64encode(Path("photo.jpg").read_bytes()).decode("ascii")
request = Request(
    "http://localhost:5000/predict",
    data=json.dumps({"image": image}).encode(),
    headers={"Content-Type": "application/json"},
)
with urlopen(request) as response:
    print(json.load(response)["predicted"])
```

See the [training notebook](angle_rotation_predictor/notebooks/model-training.ipynb), [model definition](angle_rotation_predictor/model.py) and [inference endpoint](angle_rotation_predictor/predict.py).
