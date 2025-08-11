# Changelog

All notable changes to the YOLO Segmentation API project will be documented in this file.

## [1.0.0] - 2024-01-20

### Added

#### Core Infrastructure
- **FastAPI Server Setup**: Complete REST API server with CORS middleware and error handling
- **YOLO Integration**: Ultralytics YOLO11n-seg model integration with async processing
- **Multi-Model Support**: Support for YOLO11n-seg, YOLO11s-seg, YOLO11m-seg, YOLO11l-seg, YOLO11x-seg variants
- **Dependency Management**: requirements.txt with all necessary packages (FastAPI, ultralytics, aiortc, etc.)

#### REST API Endpoints
- `GET /health` - Health check endpoint
- `GET /models` - List supported YOLO models  
- `POST /api/v1/predict/upload` - Image upload with multipart form data
- `POST /api/v1/predict/base64` - Base64 encoded image processing
- `POST /api/v1/predict/url` - Image processing from URL

#### WebSocket Implementation
- **Real-time Streaming**: WebSocket endpoint at `/ws` for live video processing
- **Connection Management**: Connection pooling and configuration per client
- **Frame Processing**: Async video frame processing with YOLO segmentation
- **Dynamic Configuration**: Runtime model switching and parameter adjustment

#### WebRTC Support  
- **Peer Connection Management**: RTCPeerConnection setup with ICE handling
- **Video Stream Processing**: Real-time YOLO processing on WebRTC streams
- **WebRTC Endpoints**: `/webrtc/offer` and `/webrtc/ice` for signaling

#### YOLO Service Features
- **Async Processing**: Non-blocking YOLO inference using thread pools
- **Multiple Input Formats**: Support for file upload, base64, bytes, and numpy arrays
- **Segmentation Output**: Complete segmentation masks with metadata
- **Configurable Parameters**: Adjustable confidence thresholds and IOU settings
- **Result Formatting**: JSON-serializable output with bounding boxes and masks

#### Frontend Demo
- **Modern UI**: Responsive design with gradient backgrounds and animations
- **Image Upload**: Drag-and-drop interface with preview
- **WebSocket Demo**: Live camera streaming with real-time processing
- **WebRTC Demo**: Peer-to-peer video streaming (foundation)
- **Interactive Controls**: Dynamic model selection and parameter adjustment
- **Results Display**: Formatted JSON output with syntax highlighting

#### Technical Features
- **Async Architecture**: Full async/await pattern throughout the application
- **Error Handling**: Comprehensive error handling with user-friendly messages
- **Static File Serving**: Frontend assets served via FastAPI StaticFiles
- **Cross-Origin Support**: CORS configuration for web frontend integration
- **Video Processing**: OpenCV integration for frame manipulation and visualization

### Project Structure
```
yolo-api-server/
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI application entry point
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py          # REST API endpoints
│   ├── models/
│   │   ├── __init__.py
│   │   └── yolo_service.py    # YOLO segmentation service
│   ├── websocket/
│   │   ├── __init__.py
│   │   └── handlers.py        # WebSocket connection handlers
│   └── webrtc/
│       ├── __init__.py
│       └── peer_connection.py # WebRTC peer connection management
├── static/
│   ├── index.html             # Frontend demo interface
│   └── app.js                 # Frontend JavaScript logic
├── requirements.txt           # Python dependencies
└── CHANGELOG.md              # This file
```

### Configuration
- **Default Model**: YOLO11n-seg.pt for optimal speed/accuracy balance
- **Default Confidence**: 0.25 threshold for object detection
- **Default IOU**: 0.45 threshold for non-maximum suppression  
- **Server Host**: 0.0.0.0:8000 with hot reload in development
- **WebSocket FPS**: 5 FPS for real-time processing balance

### Dependencies
- `fastapi==0.104.1` - Modern web framework
- `ultralytics==8.0.206` - YOLO model implementation
- `aiortc==1.6.0` - WebRTC functionality
- `opencv-python==4.8.1.78` - Computer vision operations
- `websockets==12.0` - WebSocket protocol support
- `uvicorn[standard]==0.24.0` - ASGI server

### Usage Examples

#### REST API
```bash
# Upload image file
curl -X POST "http://localhost:8000/api/v1/predict/upload" \
  -F "file=@image.jpg" \
  -F "model_name=yolo11n-seg.pt" \
  -F "confidence=0.25"

# Base64 image processing  
curl -X POST "http://localhost:8000/api/v1/predict/base64" \
  -H "Content-Type: application/json" \
  -d '{"image_data": "data:image/jpeg;base64,..."}'
```

#### WebSocket Connection
```javascript
const ws = new WebSocket('ws://localhost:8000/ws');
ws.onopen = () => {
  ws.send(JSON.stringify({
    type: 'config',
    config: { model_name: 'yolo11n-seg.pt', confidence: 0.25 }
  }));
};
```

### Performance Notes
- **Model Loading**: Models cached after first load for subsequent requests
- **Async Processing**: Non-blocking inference using thread pool execution
- **Memory Management**: Efficient numpy array handling for image processing
- **WebSocket Optimization**: 5 FPS frame rate balances performance and accuracy

### Testing Implementation
- **Comprehensive Test Suite**: 70 tests covering all endpoints and functionality
- **95% Code Coverage**: Thorough testing of API routes, WebSocket handlers, WebRTC, and YOLO service
- **Test Categories**:
  - REST API endpoint tests (health, models, upload, base64, URL processing)
  - WebSocket connection and message handling tests
  - WebRTC peer connection and video transform tests
  - YOLO service functionality and model selection tests
- **Test Infrastructure**:
  - pytest configuration with async support
  - Comprehensive mocking for YOLO models and external dependencies
  - Test fixtures for sample images, WebSocket messages, and WebRTC data
  - Parallel test execution with detailed reporting

### Visualization System [NEW in v1.1.0]
- **Comprehensive Visualization Tools**: Complete toolkit for plotting segmentation results on images
- **Multiple Output Formats**: Support for OpenCV, matplotlib, and base64-encoded images
- **Customizable Annotations**: Configurable bounding boxes, labels, confidence scores, and mask overlays
- **Color Management**: Consistent color assignment for object classes with hex color support
- **API Integration**: New visualization endpoints integrated with existing prediction workflow

#### Visualization Features
- **OpenCV Rendering**: High-performance visualization using OpenCV with customizable parameters
- **Matplotlib Support**: Publication-ready plots with side-by-side comparisons
- **Base64 Image Generation**: Direct integration with web frontends via data URLs
- **Flexible Configuration**: Control over transparency, line thickness, label display
- **Mask Overlay**: Colored segmentation masks with alpha blending
- **Responsive Design**: Automatic mask resizing to match image dimensions

#### New API Endpoints
- `POST /api/v1/visualize/upload` - Upload image and return annotated result
- `POST /api/v1/visualize/base64` - Process base64 image with visualization
- `POST /api/v1/visualize/url` - Fetch image from URL and return annotated version

#### Frontend Integration
- **Interactive Visualization**: New "Process & Visualize" button in demo interface
- **Real-time Display**: Immediate display of annotated images with segmentation overlays
- **Parameter Control**: Frontend controls for visualization customization

### Test Results
```
92 tests passed, 95% coverage
- REST API Tests: 21/21 ✅ (includes 3 new visualization tests)
- Visualization Tests: 19/19 ✅ [NEW]
- WebRTC Tests: 19/19 ✅  
- WebSocket Tests: 15/15 ✅
- YOLO Service Tests: 18/18 ✅
```

### Future Enhancements
- GPU acceleration support
- Batch processing for multiple images
- Model fine-tuning endpoints
- Advanced WebRTC features (TURN server support)
- Prometheus metrics integration
- Docker containerization