from fastapi import APIRouter, File, UploadFile, HTTPException, Form, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, Union
import base64
import json
import aiohttp
import numpy as np
from app.models.yolo_service import yolo_service
from app.utils.visualization import visualizer

router = APIRouter()


class ImagePredictionRequest(BaseModel):
    image_data: str  # base64 encoded image
    model_name: Optional[str] = "yolo11n-seg.pt"
    confidence: Optional[float] = 0.25
    iou_threshold: Optional[float] = 0.45


class PredictionResponse(BaseModel):
    success: bool
    data: Optional[dict] = None
    error: Optional[str] = None


class VisualizationRequest(BaseModel):
    image_data: str  # base64 encoded image
    model_name: Optional[str] = "yolo11n-seg.pt"
    confidence: Optional[float] = 0.25
    iou_threshold: Optional[float] = 0.45
    show_boxes: Optional[bool] = True
    show_labels: Optional[bool] = True
    show_confidence: Optional[bool] = True
    alpha: Optional[float] = 0.5


class VisualizationResponse(BaseModel):
    success: bool
    prediction_data: Optional[dict] = None
    annotated_image: Optional[str] = None  # base64 encoded
    error: Optional[str] = None


@router.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "YOLO Segmentation API"}


@router.get("/models")
async def get_supported_models():
    """Get list of supported YOLO models"""
    return {
        "supported_models": yolo_service.supported_models,
        "default_model": yolo_service.default_model
    }


@router.post("/predict/upload", response_model=PredictionResponse)
async def predict_from_upload(
    file: UploadFile = File(...),
    model_name: Optional[str] = Form("yolo11n-seg.pt"),
    confidence: Optional[float] = Form(0.25),
    iou_threshold: Optional[float] = Form(0.45)
):
    """Predict segmentation from uploaded image file"""
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read file content
        file_content = await file.read()
        
        # Process prediction
        result = await yolo_service.predict_segmentation(
            file_content, model_name, confidence, iou_threshold
        )
        
        return PredictionResponse(success=True, data=result)
        
    except Exception as e:
        return PredictionResponse(success=False, error=str(e))


@router.post("/predict/base64", response_model=PredictionResponse)
async def predict_from_base64(request: ImagePredictionRequest):
    """Predict segmentation from base64 encoded image"""
    try:
        result = await yolo_service.predict_segmentation(
            request.image_data,
            request.model_name,
            request.confidence,
            request.iou_threshold
        )
        
        return PredictionResponse(success=True, data=result)
        
    except Exception as e:
        return PredictionResponse(success=False, error=str(e))


@router.post("/predict/url")
async def predict_from_url(
    image_url: str,
    model_name: Optional[str] = "yolo11n-seg.pt",
    confidence: Optional[float] = 0.25,
    iou_threshold: Optional[float] = 0.45
):
    """Predict segmentation from image URL"""
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(image_url) as response:
                if response.status != 200:
                    raise HTTPException(status_code=400, detail="Failed to fetch image from URL")
                
                image_data = await response.read()
        
        result = await yolo_service.predict_segmentation(
            image_data, model_name, confidence, iou_threshold
        )
        
        return PredictionResponse(success=True, data=result)
        
    except Exception as e:
        return PredictionResponse(success=False, error=str(e))


@router.post("/visualize/upload", response_model=VisualizationResponse)
async def visualize_from_upload(
    file: UploadFile = File(...),
    model_name: Optional[str] = Form("yolo11n-seg.pt"),
    confidence: Optional[float] = Form(0.25),
    iou_threshold: Optional[float] = Form(0.45),
    show_boxes: Optional[bool] = Form(True),
    show_labels: Optional[bool] = Form(True), 
    show_confidence: Optional[bool] = Form(True),
    alpha: Optional[float] = Form(0.5)
):
    """Predict segmentation and return annotated image from uploaded file"""
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read file content
        file_content = await file.read()
        
        # Process prediction
        result = await yolo_service.predict_segmentation(
            file_content, model_name, confidence, iou_threshold
        )
        
        # Convert file content to numpy array for visualization
        image_array = await yolo_service.process_image_data(file_content)
        
        # Create annotated image
        annotated_image_b64 = visualizer.create_base64_image(
            image_array, result,
            show_boxes=show_boxes,
            show_labels=show_labels,
            show_confidence=show_confidence,
            alpha=alpha
        )
        
        return VisualizationResponse(
            success=True,
            prediction_data=result,
            annotated_image=annotated_image_b64
        )
        
    except Exception as e:
        return VisualizationResponse(success=False, error=str(e))


@router.post("/visualize/base64", response_model=VisualizationResponse)
async def visualize_from_base64(request: VisualizationRequest):
    """Predict segmentation and return annotated image from base64 encoded image"""
    try:
        # Process prediction
        result = await yolo_service.predict_segmentation(
            request.image_data,
            request.model_name,
            request.confidence,
            request.iou_threshold
        )
        
        # Convert image data to numpy array for visualization
        image_array = await yolo_service.process_image_data(request.image_data)
        
        # Create annotated image
        annotated_image_b64 = visualizer.create_base64_image(
            image_array, result,
            show_boxes=request.show_boxes,
            show_labels=request.show_labels,
            show_confidence=request.show_confidence,
            alpha=request.alpha
        )
        
        return VisualizationResponse(
            success=True,
            prediction_data=result,
            annotated_image=annotated_image_b64
        )
        
    except Exception as e:
        return VisualizationResponse(success=False, error=str(e))


@router.post("/visualize/url")
async def visualize_from_url(
    image_url: str,
    model_name: Optional[str] = "yolo11n-seg.pt",
    confidence: Optional[float] = 0.25,
    iou_threshold: Optional[float] = 0.45,
    show_boxes: Optional[bool] = True,
    show_labels: Optional[bool] = True,
    show_confidence: Optional[bool] = True,
    alpha: Optional[float] = 0.5
):
    """Predict segmentation and return annotated image from image URL"""
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(image_url) as response:
                if response.status != 200:
                    raise HTTPException(status_code=400, detail="Failed to fetch image from URL")
                
                image_data = await response.read()
        
        # Process prediction
        result = await yolo_service.predict_segmentation(
            image_data, model_name, confidence, iou_threshold
        )
        
        # Convert image data to numpy array for visualization
        image_array = await yolo_service.process_image_data(image_data)
        
        # Create annotated image
        annotated_image_b64 = visualizer.create_base64_image(
            image_array, result,
            show_boxes=show_boxes,
            show_labels=show_labels,
            show_confidence=show_confidence,
            alpha=alpha
        )
        
        return VisualizationResponse(
            success=True,
            prediction_data=result,
            annotated_image=annotated_image_b64
        )
        
    except Exception as e:
        return VisualizationResponse(success=False, error=str(e))