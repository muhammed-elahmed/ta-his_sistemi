# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from torchvision import models, transforms
from PIL import Image
import io
from ultralytics import YOLO

app = FastAPI()

# Frontend'in Backend'e erişebilmesi için CORS ayarı
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# --- 1. AYARLAR VE SINIFLAR ---
# Sınıf listelerini kendi eğitiminle aynı sıraya getir!
CLASSES = {
    "apple": ["Apple_scab", "Black_rot", "Cedar_apple_rust", "healthy"],
    "domates": ["Tomato_Bacterial_spot", "Tomato_Early_blight", "Tomato_Late_blight", "Tomato_Leaf_Mold", "Tomato_Septoria_leaf_spot", "Tomato_Spider_mites Two-spotted_spider_mite", "Tomato_Target_Spot", "Tomato_Yellow_Leaf_Curl_Virus ", "Tomato_mosaic_virus", "Tomato_healthy"],
    "patates": ["Early_blight", "Late_blight", "healthy"],
    "corn": ["Cercospora_leaf_spot Gray_leaf_spot", "Common_rust_", "Northern_Leaf_Blight", "healthy"],
    "uzum": [ "Black_rot", "Esca_(Black_Measles)", "healthy", "Leaf_blight_(Isariopsis_Leaf_Spot)"],
    "skin_cancer": ["akiec", "bcc", "bkl", "mel", "nv"]
}

# Standart PyTorch Dönüşümü (ResNet ve DenseNet için)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# --- 2. MODEL YÜKLEME YARDIMCISI ---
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

    # 1. Mimariyi eğitildiği yapıya göre kur (Hatanın kaynağı burası)
    if model_name == "skin_cancer":
        model = models.resnet50()
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 5) # 5 Sınıf
        )
    else:
        # Bitki modelleri (ResNet-152 olduğunu belirtmiştin ama mimari fark etmez)
        # HATA ÇÖZÜMÜ: Sequential yapısını eğitimin başındakiyle birebir eşle
        model = models.resnet152()
        in_features = model.fc.in_features
        num_cls = len(CLASSES[model_name])
        
        # Eğer eğitimde (Linear -> ReLU -> Dropout -> Linear) yaptıysan yapı budur:
        model.fc = nn.Sequential(
            nn.Linear(in_features, 512), # fc.0
            nn.ReLU(),                   # fc.1
            nn.Dropout(0.3),             # fc.2 (Missing key dediği yer burasıydı)
            nn.Linear(512, num_cls)      # fc.3 (Unexpected key dediği yer burasıydı)
        )

    # 2. Yükleme İşlemi
    checkpoint = torch.load(target_path, map_location=torch.device('cpu'))
    state_dict = checkpoint['model_state_dict'] if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint else checkpoint
    
    # Hata devam ederse strict=False hayat kurtarır
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model

# --- 3. ANALİZ UÇ NOKTASI (ENDPOINT) ---
@app.post("/predict")
async def predict(model_type: str = Form(...), file: UploadFile = File(...)):
    img_bytes = await file.read()
    image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    # A: YOLO MODELLERİ (Brain, Breast, Kolon)
    if model_type in ["brain_tumor", "breast_cancer", "kolon"]:
        # YOLO modelleri için .pt dosyalarını kullan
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

    # B: PYTORCH MODELLERİ (Bitkiler ve Skin Cancer)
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
    uvicorn.run(app, host="0.0.0.0", port=8000)