import io, json
import torch, torchvision.transforms as T
from flask import Flask, request, jsonify
from PIL import Image
from torchvision.models import resnet50

app = Flask(__name__)
METRICS = json.load(open("metrics.json"))
ck = torch.load("model.pt", map_location="cpu")
CLASSES = ck["classes"]
net = resnet50(); net.fc = torch.nn.Linear(2048, len(CLASSES))
net.load_state_dict(ck["state_dict"]); net.eval()
tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

@app.get("/accuracy")
def accuracy(): return jsonify(METRICS)

@app.post("/predict")
def predict():
    if "image" not in request.files: return jsonify({"error": "file field 'image' required"}), 400
    img = Image.open(io.BytesIO(request.files["image"].read())).convert("RGB")
    with torch.no_grad(): p = torch.softmax(net(tf(img).unsqueeze(0)), 1)[0]
    i = int(p.argmax())
    return jsonify({"label": CLASSES[i], "confidence": round(float(p[i]), 4)})

if __name__ == "__main__": app.run(host="0.0.0.0", port=8000)
