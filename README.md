# YOLO Segmentation API Server

A high-performance REST + WebSocket/WebRTC API server for real-time object detection and segmentation using YOLO11n-seg models.

## Features

🎯 **Multiple YOLO Models**: Support for YOLO11n-seg, YOLO11s-seg, YOLO11m-seg, YOLO11l-seg, YOLO11x-seg  
📡 **Real-time Processing**: WebSocket and WebRTC streaming for live video analysis  
🖼️ **Flexible Input**: Image upload, base64, URL, and video stream processing  
⚡ **Async Architecture**: Non-blocking processing with FastAPI and asyncio  
🎨 **Interactive Demo**: Modern web interface with drag-and-drop upload  
📊 **Rich Output**: Detailed segmentation masks and metadata in JSON format

## Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/laikahhoe/yolo-api-server.git
cd yolo-api-server

# Install dependencies
pip install -r requirements.txt

# Run server
python -m app.main
```

### Access Demo

Open http://localhost:8000 in your browser to access the interactive demo.

## API Endpoints

### REST API

- `GET /health` - Health check
- `GET /models` - List supported models
- `POST /api/v1/predict/upload` - Upload image file
- `POST /api/v1/predict/base64` - Process base64 image
- `POST /api/v1/predict/url` - Process image from URL

### WebSocket

- `WS /ws` - Real-time video streaming endpoint

### WebRTC

- `POST /webrtc/offer` - WebRTC offer handling
- `POST /webrtc/ice` - ICE candidate handling

## Usage Examples

### Image Upload
```python
import requests

files = {'file': open('image.jpg', 'rb')}
data = {'model_name': 'yolo11n-seg.pt', 'confidence': 0.25}
response = requests.post('http://localhost:8000/api/v1/predict/upload', files=files, data=data)
```

### WebSocket Streaming
```javascript
const ws = new WebSocket('ws://localhost:8000/ws');
ws.send(JSON.stringify({
    type: 'frame',
    frame_data: 'data:image/jpeg;base64,...'
}));
```

## Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| model_name | yolo11n-seg-custom-v7 | YOLO model variant |
| confidence | 0.25 | Detection confidence threshold |
| iou_threshold | 0.45 | NMS IOU threshold |

## Development

```bash
# Install dev dependencies
pip install -r requirements.txt

# Run with hot reload
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## License

MIT License - see LICENSE file for details.