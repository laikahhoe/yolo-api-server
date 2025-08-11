import pytest
import numpy as np
import base64
import io
from PIL import Image
from unittest.mock import AsyncMock, MagicMock, patch

from app.models.yolo_service import YOLOSegmentationService


class TestYOLOServiceInitialization:
    """Test YOLO service initialization"""
    
    def test_service_initialization(self):
        """Test service initializes with correct default values"""
        service = YOLOSegmentationService()
        
        assert service.models == {}
        assert service.default_model == "yolo11n-seg.pt"
        assert len(service.supported_models) == 5
        assert "yolo11n-seg.pt" in service.supported_models
        assert "yolo11x-seg.pt" in service.supported_models
    
    def test_supported_models_list(self):
        """Test that all expected models are in supported list"""
        service = YOLOSegmentationService()
        expected_models = [
            "yolo11n-seg.pt",
            "yolo11s-seg.pt", 
            "yolo11m-seg.pt",
            "yolo11l-seg.pt",
            "yolo11x-seg.pt"
        ]
        
        for model in expected_models:
            assert model in service.supported_models


class TestModelLoading:
    """Test YOLO model loading functionality"""
    
    @pytest.mark.asyncio
    async def test_load_model_success(self):
        """Test successful model loading"""
        service = YOLOSegmentationService()
        
        with patch('app.models.yolo_service.YOLO') as mock_yolo:
            mock_model = MagicMock()
            mock_yolo.return_value = mock_model
            
            result = await service.load_model("yolo11n-seg.pt")
            
            assert result == mock_model
            assert "yolo11n-seg.pt" in service.models
            mock_yolo.assert_called_once_with("yolo11n-seg.pt")
    
    @pytest.mark.asyncio
    async def test_load_model_caching(self):
        """Test that models are cached after first load"""
        service = YOLOSegmentationService()
        
        with patch('app.models.yolo_service.YOLO') as mock_yolo:
            mock_model = MagicMock()
            mock_yolo.return_value = mock_model
            
            # First load
            result1 = await service.load_model("yolo11n-seg.pt")
            # Second load (should use cache)
            result2 = await service.load_model("yolo11n-seg.pt")
            
            assert result1 == result2
            assert result1 == mock_model
            # YOLO should only be called once due to caching
            mock_yolo.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_load_unsupported_model(self):
        """Test loading unsupported model raises error"""
        service = YOLOSegmentationService()
        
        with pytest.raises(ValueError, match="Unsupported model"):
            await service.load_model("unsupported_model.pt")
    
    @pytest.mark.asyncio
    async def test_load_multiple_models(self):
        """Test loading multiple different models"""
        service = YOLOSegmentationService()
        
        with patch('app.models.yolo_service.YOLO') as mock_yolo:
            mock_yolo.side_effect = lambda x: MagicMock(name=x)
            
            model1 = await service.load_model("yolo11n-seg.pt")
            model2 = await service.load_model("yolo11s-seg.pt")
            
            assert model1 != model2
            assert len(service.models) == 2
            assert "yolo11n-seg.pt" in service.models
            assert "yolo11s-seg.pt" in service.models


class TestImageDataProcessing:
    """Test image data processing functionality"""
    
    @pytest.mark.asyncio
    async def test_process_base64_image(self, sample_image_base64):
        """Test processing base64 encoded image"""
        service = YOLOSegmentationService()
        
        result = await service.process_image_data(sample_image_base64)
        
        assert isinstance(result, np.ndarray)
        assert len(result.shape) == 3  # Height, width, channels
        assert result.shape[2] == 3    # RGB channels
    
    @pytest.mark.asyncio
    async def test_process_data_url_image(self, sample_image_data_url):
        """Test processing data URL image"""
        service = YOLOSegmentationService()
        
        result = await service.process_image_data(sample_image_data_url)
        
        assert isinstance(result, np.ndarray)
        assert len(result.shape) == 3
    
    @pytest.mark.asyncio
    async def test_process_bytes_image(self, sample_image_bytes):
        """Test processing raw bytes image"""
        service = YOLOSegmentationService()
        
        result = await service.process_image_data(sample_image_bytes)
        
        assert isinstance(result, np.ndarray)
        assert len(result.shape) == 3
    
    @pytest.mark.asyncio
    async def test_process_numpy_image(self, sample_numpy_image):
        """Test processing numpy array image"""
        service = YOLOSegmentationService()
        
        result = await service.process_image_data(sample_numpy_image)
        
        assert isinstance(result, np.ndarray)
        assert np.array_equal(result, sample_numpy_image)
    
    @pytest.mark.asyncio
    async def test_process_invalid_image_data(self):
        """Test processing invalid image data"""
        service = YOLOSegmentationService()
        
        with pytest.raises(ValueError, match="Unsupported image data format"):
            await service.process_image_data(123)  # Invalid type


class TestSegmentationPrediction:
    """Test segmentation prediction functionality"""
    
    @pytest.mark.asyncio
    async def test_predict_segmentation_with_defaults(self, sample_numpy_image):
        """Test prediction with default parameters"""
        service = YOLOSegmentationService()
        
        with patch.object(service, 'load_model') as mock_load, \
             patch.object(service, '_format_results') as mock_format:
            
            mock_model = MagicMock()
            mock_result = MagicMock()
            mock_model.predict.return_value = [mock_result]
            mock_load.return_value = mock_model
            mock_format.return_value = {"test": "result"}
            
            result = await service.predict_segmentation(sample_numpy_image)
            
            mock_load.assert_called_once_with("yolo11n-seg.pt")
            mock_model.predict.assert_called_once()
            assert result == {"test": "result"}
    
    @pytest.mark.asyncio
    async def test_predict_segmentation_custom_model(self, sample_numpy_image):
        """Test prediction with custom model"""
        service = YOLOSegmentationService()
        
        with patch.object(service, 'load_model') as mock_load, \
             patch.object(service, '_format_results') as mock_format:
            
            mock_model = MagicMock()
            mock_result = MagicMock()
            mock_model.predict.return_value = [mock_result]
            mock_load.return_value = mock_model
            mock_format.return_value = {"test": "result"}
            
            await service.predict_segmentation(
                sample_numpy_image, 
                model_name="yolo11s-seg.pt"
            )
            
            mock_load.assert_called_once_with("yolo11s-seg.pt")
    
    @pytest.mark.asyncio
    async def test_predict_segmentation_custom_parameters(self, sample_numpy_image):
        """Test prediction with custom confidence and IOU"""
        service = YOLOSegmentationService()
        
        with patch.object(service, 'load_model') as mock_load, \
             patch.object(service, '_format_results') as mock_format:
            
            mock_model = MagicMock()
            mock_result = MagicMock()
            mock_model.predict.return_value = [mock_result]
            mock_load.return_value = mock_model
            mock_format.return_value = {"test": "result"}
            
            await service.predict_segmentation(
                sample_numpy_image,
                confidence=0.5,
                iou_threshold=0.3
            )
            
            # Check that model.predict was called with custom parameters
            call_args = mock_model.predict.call_args
            assert call_args[1]['conf'] == 0.5
            assert call_args[1]['iou'] == 0.3
    
    @pytest.mark.asyncio
    async def test_process_video_frame(self, sample_numpy_image):
        """Test video frame processing"""
        service = YOLOSegmentationService()
        
        with patch.object(service, 'predict_segmentation') as mock_predict:
            mock_predict.return_value = {"frame": "result"}
            
            result = await service.process_video_frame(
                sample_numpy_image,
                model_name="yolo11m-seg.pt",
                confidence=0.3,
                iou_threshold=0.4
            )
            
            mock_predict.assert_called_once_with(
                sample_numpy_image,
                "yolo11m-seg.pt",
                0.3,
                0.4
            )
            assert result == {"frame": "result"}


class TestResultFormatting:
    """Test result formatting functionality"""
    
    @pytest.mark.asyncio
    async def test_format_results_with_detections(self):
        """Test formatting results with detections and masks"""
        service = YOLOSegmentationService()
        
        # Mock YOLO result object
        mock_result = MagicMock()
        mock_result.names = {0: "person", 1: "car"}
        mock_result.speed = {"preprocess": 5.0, "inference": 40.0, "postprocess": 3.0}
        
        # Mock boxes
        mock_boxes = MagicMock()
        mock_boxes.data.cpu().numpy.return_value = np.array([
            [10, 20, 80, 90, 0.85, 0],  # x1, y1, x2, y2, conf, cls
            [100, 150, 200, 250, 0.75, 1]
        ])
        mock_result.boxes = mock_boxes
        
        # Mock masks
        mock_masks = MagicMock()
        mock_masks.data.cpu().numpy.return_value = np.array([
            np.ones((50, 50), dtype=bool),
            np.zeros((50, 50), dtype=bool)
        ])
        mock_result.masks = mock_masks
        
        image_shape = (100, 200, 3)
        result = await service._format_results(mock_result, image_shape)
        
        # Check overall structure
        assert "image_shape" in result
        assert "detections" in result
        assert "masks" in result
        assert "metadata" in result
        
        # Check image shape
        assert result["image_shape"]["height"] == 100
        assert result["image_shape"]["width"] == 200
        assert result["image_shape"]["channels"] == 3
        
        # Check detections
        assert len(result["detections"]) == 2
        detection = result["detections"][0]
        assert detection["class_name"] == "person"
        assert detection["confidence"] == 0.85
        assert detection["bbox"]["x1"] == 10.0
        assert detection["bbox"]["width"] == 70.0
        
        # Check masks
        assert len(result["masks"]) == 2
        mask = result["masks"][0]
        assert mask["shape"] == [50, 50]
        assert isinstance(mask["data"], list)
        
        # Check metadata
        assert result["metadata"]["num_detections"] == 2
        assert result["metadata"]["processing_time"] == 48.0
    
    @pytest.mark.asyncio
    async def test_format_results_no_detections(self):
        """Test formatting results with no detections"""
        service = YOLOSegmentationService()
        
        mock_result = MagicMock()
        mock_result.boxes = None
        mock_result.masks = None
        mock_result.speed = {}
        
        image_shape = (100, 100, 3)
        result = await service._format_results(mock_result, image_shape)
        
        assert result["detections"] == []
        assert result["masks"] == []
        assert result["metadata"]["num_detections"] == 0


class TestServiceIntegration:
    """Test service integration scenarios"""
    
    @pytest.mark.asyncio
    async def test_end_to_end_prediction_flow(self, sample_image_data_url):
        """Test complete prediction flow from image data to formatted result"""
        service = YOLOSegmentationService()
        
        with patch.object(service, 'load_model') as mock_load, \
             patch('asyncio.get_event_loop') as mock_loop:
            
            # Setup mocks
            mock_model = MagicMock()
            mock_result = MagicMock()
            mock_result.names = {0: "person"}
            mock_result.speed = {"preprocess": 5.0, "inference": 40.0, "postprocess": 3.0}
            mock_result.boxes = None
            mock_result.masks = None
            
            mock_model.predict.return_value = [mock_result]
            mock_load.return_value = mock_model
            
            # Mock thread executor
            mock_executor = MagicMock()
            mock_executor.return_value = [mock_result]
            mock_loop.return_value.run_in_executor = AsyncMock(return_value=[mock_result])
            
            result = await service.predict_segmentation(sample_image_data_url)
            
            # Verify the complete flow
            assert isinstance(result, dict)
            assert "image_shape" in result
            assert "detections" in result
            assert "masks" in result
            assert "metadata" in result