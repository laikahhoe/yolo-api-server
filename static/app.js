// Global variables
let websocket = null;
let localStream = null;
let peerConnection = null;
let isWebSocketConnected = false;
let frameId = 0;

// WebSocket functionality
function toggleWebSocket() {
    if (isWebSocketConnected) {
        disconnectWebSocket();
    } else {
        connectWebSocket();
    }
}

async function connectWebSocket() {
    try {
        // Get camera access
        localStream = await navigator.mediaDevices.getUserMedia({ 
            video: { width: 640, height: 480 }, 
            audio: false 
        });
        
        document.getElementById('wsVideo').srcObject = localStream;
        
        // Connect to WebSocket
        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const wsUrl = `${protocol}//${window.location.host}/ws`;
        websocket = new WebSocket(wsUrl);
        
        websocket.onopen = function() {
            isWebSocketConnected = true;
            updateWebSocketStatus('Connected', 'connected');
            document.getElementById('wsBtn').textContent = '🔌 Disconnect';
            
            // Send configuration
            sendWebSocketConfig();
            
            // Start sending frames
            startFrameCapture();
        };
        
        websocket.onmessage = function(event) {
            const data = JSON.parse(event.data);
            handleWebSocketMessage(data);
        };
        
        websocket.onclose = function() {
            disconnectWebSocket();
        };
        
        websocket.onerror = function(error) {
            console.error('WebSocket error:', error);
            updateWebSocketStatus('Error: ' + error.message, 'disconnected');
        };
        
    } catch (error) {
        console.error('Error accessing camera:', error);
        updateWebSocketStatus('Camera access denied', 'disconnected');
    }
}

function disconnectWebSocket() {
    isWebSocketConnected = false;
    
    if (websocket) {
        websocket.close();
        websocket = null;
    }
    
    if (localStream) {
        localStream.getTracks().forEach(track => track.stop());
        localStream = null;
        document.getElementById('wsVideo').srcObject = null;
    }
    
    updateWebSocketStatus('Disconnected', 'disconnected');
    document.getElementById('wsBtn').textContent = '🔗 Connect';
    document.getElementById('wsResults').style.display = 'none';
}

function sendWebSocketConfig() {
    if (websocket && websocket.readyState === WebSocket.OPEN) {
        const config = {
            type: 'config',
            config: {
                model_name: document.getElementById('wsModel').value,
                confidence: parseFloat(document.getElementById('wsConfidence').value),
                iou_threshold: parseFloat(document.getElementById('wsIOU').value)
            }
        };
        websocket.send(JSON.stringify(config));
    }
}

function startFrameCapture() {
    const video = document.getElementById('wsVideo');
    const canvas = document.getElementById('wsCanvas');
    const ctx = canvas.getContext('2d');
    
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    
    function captureFrame() {
        if (!isWebSocketConnected || !websocket) return;
        
        // Draw video frame to canvas
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        
        // Convert to base64
        const frameData = canvas.toDataURL('image/jpeg', 0.8);
        
        // Send frame via WebSocket
        const message = {
            type: 'frame',
            frame_id: frameId++,
            timestamp: Date.now(),
            frame_data: frameData
        };
        
        if (websocket.readyState === WebSocket.OPEN) {
            websocket.send(JSON.stringify(message));
        }
        
        // Schedule next frame (adjust FPS as needed)
        setTimeout(captureFrame, 200); // 5 FPS
    }
    
    // Wait for video to be ready
    video.addEventListener('loadedmetadata', () => {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        captureFrame();
    });
    
    if (video.readyState >= 2) {
        captureFrame();
    }
}

function handleWebSocketMessage(data) {
    switch (data.type) {
        case 'prediction':
            displayWebSocketResults(data.result);
            break;
        case 'config_updated':
            console.log('Config updated:', data.config);
            break;
        case 'error':
            console.error('WebSocket error:', data.message);
            updateWebSocketStatus('Error: ' + data.message, 'disconnected');
            break;
    }
}

function displayWebSocketResults(result) {
    document.getElementById('wsResults').style.display = 'block';
    document.getElementById('wsResultsText').textContent = JSON.stringify(result, null, 2);
}

function updateWebSocketStatus(message, className) {
    const statusEl = document.getElementById('wsStatus');
    statusEl.textContent = message;
    statusEl.className = `status ${className}`;
}

// Image Upload functionality
function setupImageUpload() {
    const uploadArea = document.getElementById('uploadArea');
    const imageInput = document.getElementById('imageInput');
    
    uploadArea.addEventListener('click', () => imageInput.click());
    
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });
    
    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('dragover');
    });
    
    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleImageFile(files[0]);
        }
    });
    
    imageInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleImageFile(e.target.files[0]);
        }
    });
}

function handleImageFile(file) {
    if (!file.type.startsWith('image/')) {
        alert('Please select an image file');
        return;
    }
    
    const reader = new FileReader();
    reader.onload = (e) => {
        const uploadArea = document.getElementById('uploadArea');
        uploadArea.innerHTML = `
            <img src="${e.target.result}" style="max-width: 100%; max-height: 200px; border-radius: 8px;">
            <p style="margin-top: 10px;">Image loaded. Click "Process Image" to analyze or "Process & Visualize" to see annotations.</p>
        `;
        
        document.getElementById('uploadBtn').disabled = false;
        document.getElementById('uploadVisBtn').disabled = false;
        window.selectedImageData = e.target.result;
        window.selectedImageFile = file;
    };
    reader.readAsDataURL(file);
}

async function processUpload() {
    if (!window.selectedImageData) {
        alert('Please select an image first');
        return;
    }
    
    const btn = document.getElementById('uploadBtn');
    btn.disabled = true;
    btn.textContent = '🔄 Processing...';
    
    try {
        const requestData = {
            image_data: window.selectedImageData,
            model_name: document.getElementById('uploadModel').value,
            confidence: parseFloat(document.getElementById('uploadConfidence').value),
            iou_threshold: parseFloat(document.getElementById('uploadIOU').value)
        };
        
        const response = await fetch('/api/v1/predict/base64', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(requestData)
        });
        
        const result = await response.json();
        
        document.getElementById('uploadResults').style.display = 'block';
        document.getElementById('uploadResultsText').textContent = JSON.stringify(result, null, 2);
        
    } catch (error) {
        console.error('Error processing image:', error);
        alert('Error processing image: ' + error.message);
    } finally {
        btn.disabled = false;
        btn.textContent = '🚀 Process Image';
    }
}

async function processUploadWithVisualization() {
    if (!window.selectedImageFile) {
        alert('Please select an image first');
        return;
    }
    
    const btn = document.getElementById('uploadVisBtn');
    btn.disabled = true;
    btn.textContent = '🔄 Processing...';
    
    try {
        // Create FormData for file upload
        const formData = new FormData();
        formData.append('file', window.selectedImageFile);
        formData.append('model_name', document.getElementById('uploadModel').value);
        formData.append('confidence', document.getElementById('uploadConfidence').value);
        formData.append('iou_threshold', document.getElementById('uploadIOU').value);
        formData.append('show_boxes', 'true');
        formData.append('show_labels', 'true');
        formData.append('show_confidence', 'true');
        formData.append('alpha', '0.5');
        
        const response = await fetch('/api/v1/visualize/upload', {
            method: 'POST',
            body: formData
        });
        
        const result = await response.json();
        
        if (result.success) {
            // Show prediction results
            document.getElementById('uploadResults').style.display = 'block';
            document.getElementById('uploadResultsText').textContent = JSON.stringify(result.prediction_data, null, 2);
            
            // Show annotated image
            document.getElementById('uploadVisualization').style.display = 'block';
            document.getElementById('uploadAnnotatedImage').src = result.annotated_image;
        } else {
            alert('Error: ' + result.error);
        }
        
    } catch (error) {
        console.error('Error processing image:', error);
        alert('Error processing image: ' + error.message);
    } finally {
        btn.disabled = false;
        btn.textContent = '🎨 Process & Visualize';
    }
}

// WebRTC functionality
async function toggleWebRTC() {
    if (peerConnection) {
        stopWebRTC();
    } else {
        await startWebRTC();
    }
}

async function startWebRTC() {
    try {
        // Get camera access
        localStream = await navigator.mediaDevices.getUserMedia({ 
            video: { width: 640, height: 480 }, 
            audio: false 
        });
        
        document.getElementById('rtcLocalVideo').srcObject = localStream;
        
        // Create peer connection
        peerConnection = new RTCPeerConnection({
            iceServers: [{ urls: 'stun:stun.l.google.com:19302' }]
        });
        
        // Add local stream
        localStream.getTracks().forEach(track => {
            peerConnection.addTrack(track, localStream);
        });
        
        // Handle remote stream
        peerConnection.ontrack = (event) => {
            document.getElementById('rtcRemoteVideo').srcObject = event.streams[0];
            document.getElementById('rtcRemoteVideo').style.display = 'block';
        };
        
        // Create offer
        const offer = await peerConnection.createOffer();
        await peerConnection.setLocalDescription(offer);
        
        // Send offer to server
        const response = await fetch('/webrtc/offer', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                sdp: offer.sdp,
                type: offer.type,
                config: {
                    model_name: document.getElementById('rtcModel').value,
                    confidence: parseFloat(document.getElementById('rtcConfidence').value),
                    iou_threshold: parseFloat(document.getElementById('rtcIOU').value)
                }
            })
        });
        
        const result = await response.json();
        
        if (result.success) {
            await peerConnection.setRemoteDescription(result.answer);
            updateWebRTCStatus('Connected', 'connected');
            document.getElementById('rtcBtn').textContent = '🛑 Stop WebRTC';
        } else {
            throw new Error(result.error);
        }
        
    } catch (error) {
        console.error('Error starting WebRTC:', error);
        updateWebRTCStatus('Error: ' + error.message, 'disconnected');
    }
}

function stopWebRTC() {
    if (peerConnection) {
        peerConnection.close();
        peerConnection = null;
    }
    
    if (localStream) {
        localStream.getTracks().forEach(track => track.stop());
        localStream = null;
        document.getElementById('rtcLocalVideo').srcObject = null;
        document.getElementById('rtcRemoteVideo').srcObject = null;
        document.getElementById('rtcRemoteVideo').style.display = 'none';
    }
    
    updateWebRTCStatus('Disconnected', 'disconnected');
    document.getElementById('rtcBtn').textContent = '📹 Start WebRTC';
}

function updateWebRTCStatus(message, className) {
    const statusEl = document.getElementById('rtcStatus');
    statusEl.textContent = message;
    statusEl.className = `status ${className}`;
}

// Initialize the application
document.addEventListener('DOMContentLoaded', function() {
    setupImageUpload();
    
    // Add event listeners for config changes
    ['wsModel', 'wsConfidence', 'wsIOU'].forEach(id => {
        document.getElementById(id).addEventListener('change', () => {
            if (isWebSocketConnected) {
                sendWebSocketConfig();
            }
        });
    });
    
    console.log('YOLO Segmentation API Demo initialized');
});