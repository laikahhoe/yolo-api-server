import pytest
import asyncio
import base64
import io
from fastapi.testclient import TestClient
from PIL import Image
import numpy as np
from unittest.mock import AsyncMock, MagicMock

from app.main import app
from app.models.yolo_service import yolo_service


@pytest.fixture
def client():
    """FastAPI test client"""
    return TestClient(app)


@pytest.fixture
def sample_image_bytes():
    """Generate a simple test image as bytes"""
    # Create a simple 100x100 RGB image
    image = Image.new('RGB', (100, 100), color='red')
    img_byte_arr = io.BytesIO()
    image.save(img_byte_arr, format='JPEG')
    img_byte_arr.seek(0)
    return img_byte_arr.getvalue()


@pytest.fixture
def sample_image_base64(sample_image_bytes):
    """Convert sample image to base64"""
    return base64.b64encode(sample_image_bytes).decode('utf-8')


@pytest.fixture
def sample_image_data_url(sample_image_base64):
    """Sample image as data URL"""
    return f"data:image/jpeg;base64,{sample_image_base64}"


@pytest.fixture
def sample_numpy_image():
    """Generate a sample numpy array image"""
    return np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)


@pytest.fixture
def mock_yolo_result():
    """Mock YOLO prediction result"""
    return {
        "image_shape": {
            "height": 100,
            "width": 100,
            "channels": 3
        },
        "detections": [
            {
                "id": 0,
                "class_id": 0,
                "class_name": "person",
                "confidence": 0.85,
                "bbox": {
                    "x1": 10.0,
                    "y1": 20.0,
                    "x2": 80.0,
                    "y2": 90.0,
                    "width": 70.0,
                    "height": 70.0
                }
            }
        ],
        "masks": [
            {
                "id": 0,
                "shape": [100, 100],
                "data": [[True if (i + j) % 2 == 0 else False for j in range(100)] for i in range(100)]
            }
        ],
        "metadata": {
            "num_detections": 1,
            "processing_time": 45.2
        }
    }


@pytest.fixture
def mock_yolo_service(mock_yolo_result):
    """Mock YOLO service with predictable results"""
    async def mock_predict(*args, **kwargs):
        return mock_yolo_result
    
    async def mock_load_model(model_name):
        mock_model = MagicMock()
        mock_model.predict.return_value = [MagicMock()]
        return mock_model
    
    # Mock the service methods
    yolo_service.predict_segmentation = AsyncMock(side_effect=mock_predict)
    yolo_service.process_video_frame = AsyncMock(side_effect=mock_predict)
    yolo_service.load_model = AsyncMock(side_effect=mock_load_model)
    yolo_service.process_image_data = AsyncMock(return_value=np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
    
    return yolo_service


@pytest.fixture(autouse=True)
def setup_mock_yolo(mock_yolo_service):
    """Automatically setup mocked YOLO service for all tests"""
    pass


@pytest.fixture
def websocket_message_config():
    """Sample WebSocket configuration message"""
    return {
        "type": "config",
        "config": {
            "model_name": "yolo11n-seg.pt",
            "confidence": 0.25,
            "iou_threshold": 0.45
        }
    }


@pytest.fixture
def websocket_message_frame(sample_image_data_url):
    """Sample WebSocket frame message"""
    return {
        "type": "frame",
        "frame_id": 1,
        "timestamp": 1640995200000,
        "frame_data": sample_image_data_url
    }


@pytest.fixture
def websocket_message_ping():
    """Sample WebSocket ping message"""
    return {
        "type": "ping",
        "timestamp": 1640995200000
    }


@pytest.fixture
def webrtc_offer():
    """Sample WebRTC offer"""
    return {
        "sdp": "v=0\r\no=- 123456789 2 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\n",
        "type": "offer"
    }


@pytest.fixture
def webrtc_ice_candidate():
    """Sample WebRTC ICE candidate"""
    return {
        "candidate": "candidate:1 1 UDP 2130706431 192.168.1.100 54400 typ host",
        "sdpMLineIndex": 0,
        "sdpMid": "0"
    }