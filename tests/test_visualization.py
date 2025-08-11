import pytest
import numpy as np
import cv2
import io
from PIL import Image
import matplotlib.pyplot as plt
from unittest.mock import patch, MagicMock

from app.utils.visualization import SegmentationVisualizer


class TestSegmentationVisualizer:
    """Test segmentation visualization functionality"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.visualizer = SegmentationVisualizer()
        self.sample_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        self.sample_result = {
            "image_shape": {"height": 100, "width": 100, "channels": 3},
            "detections": [
                {
                    "id": 0,
                    "class_id": 0,
                    "class_name": "person",
                    "confidence": 0.85,
                    "bbox": {
                        "x1": 10, "y1": 20, "x2": 50, "y2": 60,
                        "width": 40, "height": 40
                    }
                },
                {
                    "id": 1,
                    "class_id": 1,
                    "class_name": "car",
                    "confidence": 0.75,
                    "bbox": {
                        "x1": 60, "y1": 30, "x2": 90, "y2": 70,
                        "width": 30, "height": 40
                    }
                }
            ],
            "masks": [
                {
                    "id": 0,
                    "shape": [100, 100],
                    "data": [[True if (i + j) % 2 == 0 else False for j in range(100)] for i in range(100)]
                },
                {
                    "id": 1,
                    "shape": [100, 100],
                    "data": [[True if (i + j) % 3 == 0 else False for j in range(100)] for i in range(100)]
                }
            ],
            "metadata": {
                "num_detections": 2,
                "processing_time": 45.2
            }
        }
    
    def test_visualizer_initialization(self):
        """Test visualizer initializes correctly"""
        assert isinstance(self.visualizer.colors, list)
        assert len(self.visualizer.colors) > 0
        assert self.visualizer.class_colors == {}
    
    def test_get_class_color(self):
        """Test consistent color assignment for classes"""
        color1 = self.visualizer.get_class_color(0)
        color2 = self.visualizer.get_class_color(0)  # Same class
        color3 = self.visualizer.get_class_color(1)  # Different class
        
        assert color1 == color2  # Same class should get same color
        assert color1 != color3  # Different classes should get different colors
        assert color1.startswith('#')  # Should be hex color
        assert len(color1) == 7  # Should be 6-digit hex + #
    
    def test_hex_to_rgb(self):
        """Test hex to RGB conversion"""
        rgb = self.visualizer.hex_to_rgb('#FF0000')
        assert rgb == (255, 0, 0)
        
        rgb = self.visualizer.hex_to_rgb('#00FF00')
        assert rgb == (0, 255, 0)
        
        rgb = self.visualizer.hex_to_rgb('#0000FF')
        assert rgb == (0, 0, 255)
        
        # Test without # prefix
        rgb = self.visualizer.hex_to_rgb('FFFFFF')
        assert rgb == (255, 255, 255)
    
    def test_plot_segmentation_opencv_with_all_features(self):
        """Test OpenCV visualization with all features enabled"""
        result = self.visualizer.plot_segmentation_opencv(
            self.sample_image,
            self.sample_result,
            alpha=0.5,
            show_boxes=True,
            show_labels=True,
            show_confidence=True
        )
        
        assert isinstance(result, np.ndarray)
        assert result.shape == self.sample_image.shape
        assert result.dtype == np.uint8
        # Result should be different from original due to annotations
        assert not np.array_equal(result, self.sample_image)
    
    def test_plot_segmentation_opencv_boxes_only(self):
        """Test OpenCV visualization with only bounding boxes"""
        result = self.visualizer.plot_segmentation_opencv(
            self.sample_image,
            self.sample_result,
            show_boxes=True,
            show_labels=False,
            show_confidence=False
        )
        
        assert isinstance(result, np.ndarray)
        assert result.shape == self.sample_image.shape
    
    def test_plot_segmentation_opencv_no_features(self):
        """Test OpenCV visualization with no features"""
        result = self.visualizer.plot_segmentation_opencv(
            self.sample_image,
            self.sample_result,
            show_boxes=False,
            show_labels=False,
            show_confidence=False
        )
        
        assert isinstance(result, np.ndarray)
        assert result.shape == self.sample_image.shape
    
    def test_plot_segmentation_opencv_empty_result(self):
        """Test OpenCV visualization with empty results"""
        empty_result = {
            "image_shape": {"height": 100, "width": 100, "channels": 3},
            "detections": [],
            "masks": [],
            "metadata": {"num_detections": 0, "processing_time": 10.0}
        }
        
        result = self.visualizer.plot_segmentation_opencv(
            self.sample_image,
            empty_result
        )
        
        assert isinstance(result, np.ndarray)
        assert result.shape == self.sample_image.shape
        # Should be very similar to original with empty results
        np.testing.assert_array_almost_equal(result, self.sample_image, decimal=0)
    
    @patch('matplotlib.pyplot.subplots')
    def test_plot_segmentation_matplotlib(self, mock_subplots):
        """Test matplotlib visualization"""
        mock_fig = MagicMock()
        mock_ax = MagicMock()
        mock_subplots.return_value = (mock_fig, mock_ax)
        
        result = self.visualizer.plot_segmentation_matplotlib(
            self.sample_image,
            self.sample_result,
            figsize=(12, 8),
            show_boxes=True,
            show_labels=True
        )
        
        assert result == mock_fig
        mock_subplots.assert_called_once_with(1, 1, figsize=(12, 8))
        mock_ax.imshow.assert_called()
        mock_ax.set_title.assert_called()
        mock_ax.axis.assert_called_with('off')
    
    @patch('matplotlib.pyplot.tight_layout')
    @patch('matplotlib.pyplot.savefig')
    def test_plot_segmentation_matplotlib_save(self, mock_savefig, mock_tight_layout):
        """Test matplotlib visualization with save"""
        with patch('matplotlib.pyplot.subplots') as mock_subplots:
            mock_fig = MagicMock()
            mock_ax = MagicMock()
            mock_subplots.return_value = (mock_fig, mock_ax)
            
            result = self.visualizer.plot_segmentation_matplotlib(
                self.sample_image,
                self.sample_result,
                save_path="/tmp/test.png"
            )
            
            mock_savefig.assert_called_once_with("/tmp/test.png", dpi=150, bbox_inches='tight')
    
    def test_create_base64_image(self):
        """Test base64 image creation"""
        with patch.object(self.visualizer, 'plot_segmentation_opencv') as mock_plot:
            # Mock the annotated image
            mock_annotated = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
            mock_plot.return_value = mock_annotated
            
            result = self.visualizer.create_base64_image(
                self.sample_image,
                self.sample_result,
                format='PNG'
            )
            
            assert isinstance(result, str)
            assert result.startswith('data:image/png;base64,')
            
            # Verify the mock was called with correct parameters
            mock_plot.assert_called_once()
    
    def test_create_base64_image_jpeg(self):
        """Test base64 image creation with JPEG format"""
        with patch.object(self.visualizer, 'plot_segmentation_opencv') as mock_plot:
            mock_annotated = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
            mock_plot.return_value = mock_annotated
            
            result = self.visualizer.create_base64_image(
                self.sample_image,
                self.sample_result,
                format='JPEG'
            )
            
            assert isinstance(result, str)
            assert result.startswith('data:image/jpeg;base64,')
    
    @patch('matplotlib.pyplot.subplots')
    def test_create_side_by_side_comparison(self, mock_subplots):
        """Test side-by-side comparison creation"""
        mock_fig = MagicMock()
        mock_ax1 = MagicMock()
        mock_ax2 = MagicMock()
        mock_subplots.return_value = (mock_fig, [mock_ax1, mock_ax2])
        
        with patch.object(self.visualizer, 'plot_segmentation_opencv') as mock_plot:
            mock_annotated = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
            mock_plot.return_value = mock_annotated
            
            result = self.visualizer.create_side_by_side_comparison(
                self.sample_image,
                self.sample_result
            )
            
            assert result == mock_fig
            mock_subplots.assert_called_once_with(1, 2, figsize=(16, 8))
            
            # Verify both axes were used
            mock_ax1.imshow.assert_called_once()
            mock_ax2.imshow.assert_called_once()
            mock_ax1.set_title.assert_called_once()
            mock_ax2.set_title.assert_called_once()
            mock_ax1.axis.assert_called_with('off')
            mock_ax2.axis.assert_called_with('off')
    
    def test_mask_resizing(self):
        """Test mask resizing functionality"""
        # Create a smaller mask that needs resizing
        small_result = {
            "image_shape": {"height": 100, "width": 100, "channels": 3},
            "detections": [
                {
                    "id": 0,
                    "class_id": 0,
                    "class_name": "person",
                    "confidence": 0.85,
                    "bbox": {"x1": 10, "y1": 20, "x2": 50, "y2": 60, "width": 40, "height": 40}
                }
            ],
            "masks": [
                {
                    "id": 0,
                    "shape": [50, 50],  # Smaller than image
                    "data": [[True if i % 2 == 0 else False for j in range(50)] for i in range(50)]
                }
            ],
            "metadata": {"num_detections": 1, "processing_time": 45.2}
        }
        
        result = self.visualizer.plot_segmentation_opencv(
            self.sample_image,
            small_result
        )
        
        assert isinstance(result, np.ndarray)
        assert result.shape == self.sample_image.shape
    
    def test_visualization_with_bgr_image(self):
        """Test visualization with BGR image format"""
        # OpenCV typically uses BGR format
        bgr_image = self.sample_image[:, :, ::-1]  # Reverse channel order
        
        result = self.visualizer.plot_segmentation_opencv(
            bgr_image,
            self.sample_result
        )
        
        assert isinstance(result, np.ndarray)
        assert result.shape == bgr_image.shape
    
    def test_color_consistency(self):
        """Test that colors remain consistent across multiple calls"""
        colors1 = [self.visualizer.get_class_color(i) for i in range(5)]
        
        # Create new visualizer instance
        new_visualizer = SegmentationVisualizer()
        colors2 = [new_visualizer.get_class_color(i) for i in range(5)]
        
        # Colors should be the same for same class IDs
        assert colors1 == colors2
    
    def test_alpha_blending_effect(self):
        """Test that alpha parameter affects the output"""
        result_low_alpha = self.visualizer.plot_segmentation_opencv(
            self.sample_image,
            self.sample_result,
            alpha=0.1
        )
        
        result_high_alpha = self.visualizer.plot_segmentation_opencv(
            self.sample_image,
            self.sample_result,
            alpha=0.9
        )
        
        # Results should be different due to different alpha values
        assert not np.array_equal(result_low_alpha, result_high_alpha)
    
    def test_line_thickness_parameter(self):
        """Test line thickness parameter"""
        result_thin = self.visualizer.plot_segmentation_opencv(
            self.sample_image,
            self.sample_result,
            line_thickness=1
        )
        
        result_thick = self.visualizer.plot_segmentation_opencv(
            self.sample_image,
            self.sample_result,
            line_thickness=5
        )
        
        assert isinstance(result_thin, np.ndarray)
        assert isinstance(result_thick, np.ndarray)
        # Both should have same shape but different appearance
        assert result_thin.shape == result_thick.shape


class TestVisualizerIntegration:
    """Test integration scenarios"""
    
    def test_end_to_end_visualization_workflow(self):
        """Test complete visualization workflow"""
        visualizer = SegmentationVisualizer()
        sample_image = np.random.randint(0, 255, (200, 300, 3), dtype=np.uint8)
        
        sample_result = {
            "image_shape": {"height": 200, "width": 300, "channels": 3},
            "detections": [
                {
                    "id": 0,
                    "class_id": 0,
                    "class_name": "person",
                    "confidence": 0.92,
                    "bbox": {"x1": 50, "y1": 60, "x2": 150, "y2": 180, "width": 100, "height": 120}
                }
            ],
            "masks": [
                {
                    "id": 0,
                    "shape": [200, 300],
                    "data": [[True if 50 < j < 150 and 60 < i < 180 else False for j in range(300)] for i in range(200)]
                }
            ],
            "metadata": {"num_detections": 1, "processing_time": 35.1}
        }
        
        # Test OpenCV visualization
        opencv_result = visualizer.plot_segmentation_opencv(sample_image, sample_result)
        assert opencv_result.shape == sample_image.shape
        
        # Test base64 creation
        base64_result = visualizer.create_base64_image(sample_image, sample_result)
        assert isinstance(base64_result, str)
        assert base64_result.startswith('data:image/')
    
    def test_error_handling_with_malformed_data(self):
        """Test error handling with malformed input data"""
        visualizer = SegmentationVisualizer()
        sample_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        # Test with missing fields
        malformed_result = {
            "detections": [],
            "metadata": {}
        }
        
        # Should not crash, should handle gracefully
        result = visualizer.plot_segmentation_opencv(sample_image, malformed_result)
        assert isinstance(result, np.ndarray)
        assert result.shape == sample_image.shape