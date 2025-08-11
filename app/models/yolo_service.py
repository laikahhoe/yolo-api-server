import asyncio
import base64
import io
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from typing import Dict, List, Optional, Union, Tuple
import json


class YOLOSegmentationService:
    """YOLO segmentation service supporting multiple model variants"""
    
    def __init__(self):
        self.models: Dict[str, YOLO] = {}
        self.supported_models = [
            "yolo11n-seg.pt",
            "yolo11s-seg.pt", 
            "yolo11m-seg.pt",
            "yolo11l-seg.pt",
            "yolo11x-seg.pt",
            "yolo11n-seg-custom-v7.pt"
        ]
        self.default_model = "yolo11n-seg-custom-v7.pt"
        
    async def load_model(self, model_name: str) -> YOLO:
        """Load YOLO model asynchronously"""
        if model_name not in self.models:
            if model_name not in self.supported_models:
                raise ValueError(f"Unsupported model: {model_name}")
            
            # Load model in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            model = await loop.run_in_executor(None, YOLO, model_name)
            self.models[model_name] = model
            
        return self.models[model_name]
    
    async def process_image_data(self, image_data: Union[str, bytes, np.ndarray]) -> np.ndarray:
        """Convert various image input formats to numpy array"""
        if isinstance(image_data, str):
            # Base64 encoded image
            if image_data.startswith('data:image'):
                image_data = image_data.split(',')[1]
            
            image_bytes = base64.b64decode(image_data)
            image = Image.open(io.BytesIO(image_bytes))
            return np.array(image)
            
        elif isinstance(image_data, bytes):
            # Raw bytes
            image = Image.open(io.BytesIO(image_data))
            return np.array(image)
            
        elif isinstance(image_data, np.ndarray):
            # Already numpy array
            return image_data
            
        else:
            raise ValueError("Unsupported image data format")
    
    async def predict_segmentation(
        self, 
        image_data: Union[str, bytes, np.ndarray],
        model_name: str = None,
        confidence: float = 0.25,
        iou_threshold: float = 0.45
    ) -> Dict:
        """Perform segmentation prediction on image"""
        if model_name is None:
            model_name = self.default_model
            
        # Load model
        model = await self.load_model(model_name)
        
        # Process image
        image_array = await self.process_image_data(image_data)
        
        # Run prediction in thread pool
        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(
            None, 
            lambda: model.predict(
                image_array, 
                conf=confidence,
                iou=iou_threshold,
                verbose=True
            )
        )
        
        return await self._format_results(results[0], image_array.shape)
    
    async def _format_results(self, result, image_shape: Tuple[int, int, int]) -> Dict:
        """Format YOLO results into JSON-serializable format"""
        formatted_result = {
            "image_shape": {
                "height": image_shape[0],
                "width": image_shape[1],
                "channels": image_shape[2] if len(image_shape) == 3 else 1
            },
            "detections": [],
            "masks": [],
            "metadata": {
                "num_detections": 0,
                "processing_time": getattr(result, 'speed', {}).get('preprocess', 0) + 
                                getattr(result, 'speed', {}).get('inference', 0) + 
                                getattr(result, 'speed', {}).get('postprocess', 0)
            }
        }
        
        if result.boxes is not None:
            boxes = result.boxes.data.cpu().numpy()
            formatted_result["metadata"]["num_detections"] = len(boxes)
            
            for i, box in enumerate(boxes):
                x1, y1, x2, y2, conf, cls = box
                detection = {
                    "id": i,
                    "class_id": int(cls),
                    "class_name": result.names[int(cls)],
                    "confidence": float(conf),
                    "bbox": {
                        "x1": float(x1),
                        "y1": float(y1),
                        "x2": float(x2),
                        "y2": float(y2),
                        "width": float(x2 - x1),
                        "height": float(y2 - y1)
                    }
                }
                formatted_result["detections"].append(detection)
        
        if result.masks is not None:
            masks_data = result.masks.data.cpu().numpy()
            for i, mask in enumerate(masks_data):
                # Convert mask to list for JSON serialization
                mask_list = mask.astype(bool).tolist()
                formatted_result["masks"].append({
                    "id": i,
                    "shape": list(mask.shape),
                    "data": mask_list
                })
        
        return formatted_result
    
    async def process_video_frame(
        self,
        frame: np.ndarray,
        model_name: str = None,
        confidence: float = 0.25,
        iou_threshold: float = 0.45
    ) -> Dict:
        """Process single video frame for real-time streaming"""
        return await self.predict_segmentation(
            frame, model_name, confidence, iou_threshold
        )


# Global service instance
yolo_service = YOLOSegmentationService()