from fastapi import FastAPI, WebSocket, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
import json
import uvicorn

from app.api.routes import router as api_router
from app.websocket.handlers import handle_websocket_connection
from app.webrtc.peer_connection import webrtc_manager

# Create FastAPI app
app = FastAPI(
    title="YOLO Segmentation API",
    description="REST + WebSocket/WebRTC API for YOLO11n-seg segmentation prediction",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(api_router, prefix="/api/v1")

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Serve main demo page"""
    with open("static/index.html", "r") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time video processing"""
    await handle_websocket_connection(websocket)


@app.post("/webrtc/offer")
async def webrtc_offer(request: Request):
    """Handle WebRTC offer"""
    try:
        data = await request.json()
        
        # Create peer connection
        pc = await webrtc_manager.create_peer_connection()
        
        # Handle the offer
        answer = await webrtc_manager.handle_offer(pc, data)
        
        return {"success": True, "answer": answer}
        
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.post("/webrtc/ice")
async def webrtc_ice_candidate(request: Request):
    """Handle WebRTC ICE candidate"""
    try:
        data = await request.json()
        # ICE candidate handling would be implemented here
        return {"success": True}
        
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.on_event("startup")
async def startup_event():
    """Startup event handler"""
    print("YOLO Segmentation API server starting up...")
    print("Available endpoints:")
    print("  - REST API: /api/v1/")
    print("  - WebSocket: /ws")
    print("  - WebRTC: /webrtc/")
    print("  - Demo: /")


@app.on_event("shutdown")
async def shutdown_event():
    """Shutdown event handler"""
    print("Shutting down YOLO Segmentation API server...")
    await webrtc_manager.cleanup()


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )