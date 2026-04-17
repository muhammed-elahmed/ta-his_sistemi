# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from torchvision import models, transforms
from PIL import Image
import io
import os
from ultralytics import YOLO

app = FastAPI()

# Frontend'in Backend'e erişebilmesi için CORS ayarı
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# --- 1. ANA SAYFAYI SUNMA (404 HATASINI ÇÖZEN KISIM) ---
@app.get("/", response_class=HTMLResponse)
async def read_index():
    # index.html artık templates klasöründe olduğu için yol güncellendi
    try:
        with open("templates/index.html", "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return "<h1>HATA: templates/index.html dosyası bulunamadı!</h1>"

# --- 2. AYARLAR VE SINIFLAR ---
CLASSES = {
    "apple": ["Apple_scab", "Black_rot", "Cedar_apple_rust", "healthy"],
    "domates": ["Tomato_Bacterial_spot", "Tomato_Early_blight", "Tomato_Late_blight", "Tomato_Leaf_Mold", "Tomato_Septoria_leaf_spot", "Tomato_Spider_mites Two-spotted_spider_mite", "Tomato_Target_Spot", "Tomato_Yellow_Leaf_Curl_Virus ", "Tomato_mosaic_virus", "Tomato_healthy"],
    "patates": ["Early_blight", "Late_blight", "healthy"],
    "corn": ["Cercospora_leaf_spot Gray_leaf_spot", "Common_rust_", "Northern_Leaf_Blight", "healthy"],
    "uzum": [ "Black_rot", "Esca_(Black_Measles)", "healthy", "Leaf_blight_(Isariopsis_Leaf_Spot)"],
    "skin_cancer": ["akiec", "bcc", "bkl", "mel", "nv"]
}

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# --- 3. MODEL YÜKLEME YARDIMCISI ---
def get_model(model_name):
    model_files = {
        "apple": "apple_modeli.pth",
        "domates": "domates_modeli.pth",
        "corn": "corn_modeli.pth",
        "uzum": "uzum_modeli.pth",
        "patates": "patates.pth",
        "skin_cancer": "skin_cancer_new.pth"
    }
    
    target_path = model_files.get(model_name)

    if model_name == "skin_cancer":
        model = models.resnet50()
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 5)
        )
    else:
        model = models.resnet152()
        in_features = model.fc.in_features
        num_cls = len(CLASSES[model_name])
        
        model.fc = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_cls)
        )

    # CPU üzerinde yükle (Render için zorunlu)
    checkpoint = torch.load(target_path, map_location=torch.device('cpu'))
    state_dict = checkpoint['model_state_dict'] if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint else checkpoint
    
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model

# --- 4. ANALİZ ENDPOINT'İ ---
@app.post("/predict")
async def predict(model_type: str = Form(...), file: UploadFile = File(...)):
    img_bytes = await file.read()
    image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    if model_type in ["brain_tumor", "breast_cancer", "kolon"]:
        yolo_path = "brain_tomur.pt" if model_type == "brain_tumor" else f"{model_type}.pt"
        yolo_model = YOLO(yolo_path)
        results = yolo_model(image)
        
        detections = []
        for r in results:
            for box in r.boxes:
                detections.append({
                    "label": r.names[int(box.cls)],
                    "conf": float(box.conf)
                })
        return {"result": detections if detections else "Temiz / Tespit Edilemedi"}

    else:
        model = get_model(model_type)
        input_tensor = transform(image).unsqueeze(0)
        with torch.no_grad():
            output = model(input_tensor)
            _, predicted = torch.max(output, 1)
            prediction_text = CLASSES[model_type][predicted.item()]
        return {"result": prediction_text}

if __name__ == "__main__":
    import uvicorn
    # Render'da PORT değişkeni dinamiktir
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run(app, host="0.0.0.0", port=port)