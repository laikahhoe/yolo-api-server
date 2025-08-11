import asyncio
import json
import cv2
import numpy as np
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from aiortc.contrib.media import MediaPlayer
from aiortc.rtcrtpsender import RTCRtpSender
from av import VideoFrame
from app.models.yolo_service import yolo_service


class YOLOVideoTransform(VideoStreamTrack):
    """
    Video stream track that applies YOLO segmentation to frames
    """
    
    def __init__(self, track, model_name="yolo11n-seg.pt", confidence=0.25, iou_threshold=0.45):
        super().__init__()
        self.track = track
        self.model_name = model_name
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        
    async def recv(self):
        frame = await self.track.recv()
        
        # Convert frame to numpy array
        img = frame.to_ndarray(format="bgr24")
        
        try:
            # Process with YOLO
            result = await yolo_service.process_video_frame(
                img, self.model_name, self.confidence, self.iou_threshold
            )
            
            # Draw segmentation masks on frame
            processed_img = await self.draw_segmentation(img, result)
            
            # Convert back to VideoFrame
            new_frame = VideoFrame.from_ndarray(processed_img, format="bgr24")
            new_frame.pts = frame.pts
            new_frame.time_base = frame.time_base
            
            return new_frame
            
        except Exception as e:
            print(f"Error processing frame: {e}")
            return frame
    
    async def draw_segmentation(self, img: np.ndarray, result: dict) -> np.ndarray:
        """Draw segmentation results on image"""
        output_img = img.copy()
        
        # Draw bounding boxes and labels
        for detection in result.get("detections", []):
            bbox = detection["bbox"]
            x1, y1 = int(bbox["x1"]), int(bbox["y1"])
            x2, y2 = int(bbox["x2"]), int(bbox["y2"])
            
            # Draw rectangle
            cv2.rectangle(output_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f"{detection['class_name']}: {detection['confidence']:.2f}"
            cv2.putText(output_img, label, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Draw segmentation masks
        for mask_data in result.get("masks", []):
            mask = np.array(mask_data["data"], dtype=np.uint8) * 255
            
            # Resize mask to match image dimensions
            h, w = output_img.shape[:2]
            mask_resized = cv2.resize(mask, (w, h))
            
            # Create colored overlay
            colored_mask = np.zeros_like(output_img)
            colored_mask[:, :, 1] = mask_resized  # Green channel
            
            # Blend with original image
            alpha = 0.3
            output_img = cv2.addWeighted(output_img, 1-alpha, colored_mask, alpha, 0)
        
        return output_img


class WebRTCConnectionManager:
    """Manage WebRTC peer connections"""
    
    def __init__(self):
        self.pcs = set()
    
    async def create_peer_connection(self):
        """Create new peer connection"""
        pc = RTCPeerConnection()
        self.pcs.add(pc)
        
        @pc.on("connectionstatechange")
        async def on_connectionstatechange():
            print(f"Connection state is {pc.connectionState}")
            if pc.connectionState == "closed":
                self.pcs.discard(pc)
        
        return pc
    
    async def handle_offer(self, pc: RTCPeerConnection, offer_data: dict):
        """Handle WebRTC offer"""
        offer = RTCSessionDescription(sdp=offer_data["sdp"], type=offer_data["type"])
        await pc.setRemoteDescription(offer)
        
        # Create answer
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)
        
        return {
            "sdp": pc.localDescription.sdp,
            "type": pc.localDescription.type
        }
    
    async def handle_ice_candidate(self, pc: RTCPeerConnection, candidate_data: dict):
        """Handle ICE candidate"""
        if candidate_data:
            await pc.addIceCandidate(candidate_data)
    
    async def add_video_track(self, pc: RTCPeerConnection, track_config: dict):
        """Add YOLO-processed video track"""
        # For now, create a simple video track
        # In production, this would be connected to actual camera/video input
        transform = YOLOVideoTransform(
            None,  # Would be actual video track
            track_config.get("model_name", "yolo11n-seg.pt"),
            track_config.get("confidence", 0.25),
            track_config.get("iou_threshold", 0.45)
        )
        
        pc.addTrack(transform)
    
    async def cleanup(self):
        """Cleanup all peer connections"""
        coros = [pc.close() for pc in self.pcs]
        await asyncio.gather(*coros)
        self.pcs.clear()


# Global WebRTC manager
webrtc_manager = WebRTCConnectionManager()