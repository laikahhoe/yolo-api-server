import asyncio
import json
import base64
import cv2
import numpy as np
from fastapi import WebSocket, WebSocketDisconnect
from typing import Dict, List
from app.models.yolo_service import yolo_service


class ConnectionManager:
    """Manage WebSocket connections"""
    
    def __init__(self):
        self.active_connections: List[WebSocket] = []
        self.connection_configs: Dict[WebSocket, dict] = {}
    
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        self.connection_configs[websocket] = {
            "model_name": "yolo11n-seg.pt",
            "confidence": 0.25,
            "iou_threshold": 0.45
        }
    
    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        if websocket in self.connection_configs:
            del self.connection_configs[websocket]
    
    async def send_personal_message(self, message: dict, websocket: WebSocket):
        await websocket.send_text(json.dumps(message))
    
    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            await connection.send_text(json.dumps(message))


manager = ConnectionManager()


async def handle_websocket_connection(websocket: WebSocket):
    """Handle WebSocket connection for real-time video processing"""
    await manager.connect(websocket)
    
    try:
        while True:
            # Receive message from client
            data = await websocket.receive_text()
            message = json.loads(data)
            
            message_type = message.get("type")
            
            if message_type == "config":
                # Update configuration for this connection
                config = message.get("config", {})
                manager.connection_configs[websocket].update(config)
                
                await manager.send_personal_message({
                    "type": "config_updated",
                    "config": manager.connection_configs[websocket]
                }, websocket)
            
            elif message_type == "frame":
                # Process video frame
                await process_frame_message(websocket, message)
            
            elif message_type == "ping":
                # Respond to ping
                await manager.send_personal_message({
                    "type": "pong",
                    "timestamp": message.get("timestamp")
                }, websocket)
            
            else:
                await manager.send_personal_message({
                    "type": "error",
                    "message": f"Unknown message type: {message_type}"
                }, websocket)
                
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        await manager.send_personal_message({
            "type": "error",
            "message": str(e)
        }, websocket)
        manager.disconnect(websocket)


async def process_frame_message(websocket: WebSocket, message: dict):
    """Process incoming video frame"""
    try:
        config = manager.connection_configs[websocket]
        
        # Extract frame data
        frame_data = message.get("frame_data")
        if not frame_data:
            raise ValueError("No frame data provided")
        
        # Decode frame
        if frame_data.startswith('data:image'):
            frame_data = frame_data.split(',')[1]
        
        frame_bytes = base64.b64decode(frame_data)
        
        # Convert to numpy array
        nparr = np.frombuffer(frame_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            raise ValueError("Failed to decode frame")
        
        # Process with YOLO
        result = await yolo_service.process_video_frame(
            frame,
            config["model_name"],
            config["confidence"],
            config["iou_threshold"]
        )
        
        # Send result back to client
        await manager.send_personal_message({
            "type": "prediction",
            "frame_id": message.get("frame_id"),
            "timestamp": message.get("timestamp"),
            "result": result
        }, websocket)
        
    except Exception as e:
        await manager.send_personal_message({
            "type": "error",
            "message": f"Frame processing error: {str(e)}",
            "frame_id": message.get("frame_id")
        }, websocket)