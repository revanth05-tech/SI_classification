from fastapi import FastAPI
from contextlib import asynccontextmanager
from src.inference.predict import load_prediction_model,predict_image
from fastapi import UploadFile,File,HTTPException
from PIL import Image
from io import BytesIO
import tempfile
import os
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool



MAX_FILE_SIZE = 10*1024*1024 


@asynccontextmanager
async def lifespan(app:FastAPI):
    app.state.model = load_prediction_model()
    print("ResNet50 model loaded successfully")
    
    yield
    
    
    print("FastAPI application shutting down...")



app = FastAPI(
    title="Satellite Image Classification API",
    description="API for classifying satellite images using Resnet50",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
def home():
    return{
        "message":"Satillite image Classification API is running!"
    }


@app.get("/health")
def health_check():
    return{
        "status":'healthy',
        "message":"API is operational"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file must be an image"
        )

    # image_data = await file.read()
    
    image_data = await file.read(MAX_FILE_SIZE + 1)
    if len(image_data) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 10 MB limit"
        )

    try:
        image = Image.open(BytesIO(image_data))
        image_format = image.format
        image.verify()

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file"
        )

    if image_format not in ["JPEG", "PNG", "WEBP"]:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG, PNG and WEBP images are supported"
        )

    

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp:
        temp.write(image_data)
        temp_path = temp.name

    try:
        model = app.state.model

        predicted_class, confidence = await run_in_threadpool(
            predict_image, model, temp_path
        )

        return {
            "predicted_class": predicted_class,
            "confidence": round(confidence, 2)
        }
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Please try again."
        )
    finally:
        os.remove(temp_path)
   


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)     



