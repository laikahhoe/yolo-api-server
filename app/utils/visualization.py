import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap
import io
import base64
from PIL import Image
from typing import Dict, List, Tuple, Optional, Union
import random


class SegmentationVisualizer:
    """Visualization utilities for YOLO segmentation results"""
    
    def __init__(self):
        # Define a colormap for different classes
        self.colors = [
            '#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7',
            '#DDA0DD', '#98D8C8', '#F7DC6F', '#BB8FCE', '#85C1E9',
            '#F8C471', '#82E0AA', '#F1948A', '#85C1E9', '#D2B4DE',
            '#AED6F1', '#A3E4D7', '#D5DBDB', '#FADBD8', '#D1F2EB'
        ]
        self.class_colors = {}
    
    def get_class_color(self, class_id: int) -> str:
        """Get consistent color for a class ID"""
        if class_id not in self.class_colors:
            color_idx = class_id % len(self.colors)
            self.class_colors[class_id] = self.colors[color_idx]
        return self.class_colors[class_id]
    
    def hex_to_rgb(self, hex_color: str) -> Tuple[int, int, int]:
        """Convert hex color to RGB tuple"""
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    
    def plot_segmentation_opencv(
        self, 
        image: np.ndarray, 
        prediction_result: Dict,
        alpha: float = 0.5,
        show_boxes: bool = True,
        show_labels: bool = True,
        show_confidence: bool = True,
        line_thickness: int = 2
    ) -> np.ndarray:
        """
        Plot segmentation results on image using OpenCV
        
        Args:
            image: Input image as numpy array (H, W, C)
            prediction_result: YOLO prediction result dictionary
            alpha: Transparency for mask overlay (0.0 to 1.0)
            show_boxes: Whether to draw bounding boxes
            show_labels: Whether to show class labels
            show_confidence: Whether to show confidence scores
            line_thickness: Thickness of bounding box lines
            
        Returns:
            Annotated image as numpy array
        """
        annotated_image = image.copy()
        
        # Draw segmentation masks
        if prediction_result.get("masks"):
            mask_overlay = np.zeros_like(image)
            
            for i, mask_data in enumerate(prediction_result["masks"]):
                mask_array = np.array(mask_data["data"], dtype=bool)
                
                # Get corresponding detection for color
                if i < len(prediction_result.get("detections", [])):
                    detection = prediction_result["detections"][i]
                    class_id = detection["class_id"]
                    color_hex = self.get_class_color(class_id)
                    color_rgb = self.hex_to_rgb(color_hex)
                else:
                    # Default color if no detection
                    color_rgb = (255, 255, 255)
                
                # Resize mask to match image dimensions
                h, w = image.shape[:2]
                if mask_array.shape != (h, w):
                    mask_resized = cv2.resize(
                        mask_array.astype(np.uint8), (w, h), 
                        interpolation=cv2.INTER_NEAREST
                    ).astype(bool)
                else:
                    mask_resized = mask_array
                
                # Apply colored mask
                mask_overlay[mask_resized] = color_rgb
            
            # Blend mask overlay with original image
            annotated_image = cv2.addWeighted(
                annotated_image, 1 - alpha, mask_overlay, alpha, 0
            )
        
        # Draw bounding boxes and labels
        if show_boxes and prediction_result.get("detections"):
            for detection in prediction_result["detections"]:
                bbox = detection["bbox"]
                class_name = detection["class_name"]
                confidence = detection["confidence"]
                class_id = detection["class_id"]
                
                # Get color
                color_hex = self.get_class_color(class_id)
                color_rgb = self.hex_to_rgb(color_hex)
                color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])  # Convert to BGR for OpenCV
                
                # Draw bounding box
                x1, y1 = int(bbox["x1"]), int(bbox["y1"])
                x2, y2 = int(bbox["x2"]), int(bbox["y2"])
                
                cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color_bgr, line_thickness)
                
                # Create label text
                if show_labels and show_confidence:
                    label = f"{class_name}: {confidence:.2f}"
                elif show_labels:
                    label = class_name
                elif show_confidence:
                    label = f"{confidence:.2f}"
                else:
                    continue
                
                # Calculate text size and background
                font_scale = 0.6
                font_thickness = 1
                (text_width, text_height), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
                )
                
                # Draw label background
                cv2.rectangle(
                    annotated_image,
                    (x1, y1 - text_height - 10),
                    (x1 + text_width + 10, y1),
                    color_bgr,
                    -1
                )
                
                # Draw label text
                cv2.putText(
                    annotated_image,
                    label,
                    (x1 + 5, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (255, 255, 255),
                    font_thickness
                )
        
        return annotated_image
    
    def plot_segmentation_matplotlib(
        self,
        image: np.ndarray,
        prediction_result: Dict,
        figsize: Tuple[int, int] = (12, 8),
        alpha: float = 0.5,
        show_boxes: bool = True,
        show_labels: bool = True,
        show_confidence: bool = True,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot segmentation results using matplotlib
        
        Args:
            image: Input image as numpy array (H, W, C)
            prediction_result: YOLO prediction result dictionary
            figsize: Figure size (width, height)
            alpha: Transparency for mask overlay
            show_boxes: Whether to draw bounding boxes
            show_labels: Whether to show class labels
            show_confidence: Whether to show confidence scores
            save_path: Optional path to save the plot
            
        Returns:
            matplotlib Figure object
        """
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        
        # Display original image
        if image.shape[2] == 3:  # RGB
            ax.imshow(image)
        else:  # Convert BGR to RGB for matplotlib
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        # Plot segmentation masks
        if prediction_result.get("masks"):
            for i, mask_data in enumerate(prediction_result["masks"]):
                mask_array = np.array(mask_data["data"], dtype=bool)
                
                # Get corresponding detection for color
                if i < len(prediction_result.get("detections", [])):
                    detection = prediction_result["detections"][i]
                    class_id = detection["class_id"]
                    color = self.get_class_color(class_id)
                else:
                    color = '#FFFFFF'
                
                # Resize mask to match image dimensions
                h, w = image.shape[:2]
                if mask_array.shape != (h, w):
                    mask_resized = cv2.resize(
                        mask_array.astype(np.uint8), (w, h),
                        interpolation=cv2.INTER_NEAREST
                    ).astype(bool)
                else:
                    mask_resized = mask_array
                
                # Create colored mask
                colored_mask = np.zeros((h, w, 4))
                rgb = self.hex_to_rgb(color)
                colored_mask[mask_resized] = [rgb[0]/255, rgb[1]/255, rgb[2]/255, alpha]
                
                ax.imshow(colored_mask)
        
        # Plot bounding boxes and labels
        if show_boxes and prediction_result.get("detections"):
            for detection in prediction_result["detections"]:
                bbox = detection["bbox"]
                class_name = detection["class_name"]
                confidence = detection["confidence"]
                class_id = detection["class_id"]
                
                # Get color
                color = self.get_class_color(class_id)
                
                # Create rectangle patch
                rect = patches.Rectangle(
                    (bbox["x1"], bbox["y1"]),
                    bbox["width"],
                    bbox["height"],
                    linewidth=2,
                    edgecolor=color,
                    facecolor='none'
                )
                ax.add_patch(rect)
                
                # Add label
                if show_labels or show_confidence:
                    if show_labels and show_confidence:
                        label = f"{class_name}: {confidence:.2f}"
                    elif show_labels:
                        label = class_name
                    else:
                        label = f"{confidence:.2f}"
                    
                    ax.text(
                        bbox["x1"], bbox["y1"] - 5,
                        label,
                        fontsize=10,
                        color='white',
                        bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.8)
                    )
        
        # Add metadata
        metadata = prediction_result.get("metadata", {})
        title = f"YOLO Segmentation - {metadata.get('num_detections', 0)} detections"
        if metadata.get('processing_time'):
            title += f" ({metadata['processing_time']:.1f}ms)"
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        ax.axis('off')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def create_base64_image(
        self,
        image: np.ndarray,
        prediction_result: Dict,
        format: str = 'PNG',
        **kwargs
    ) -> str:
        """
        Create base64 encoded image with segmentation overlay
        
        Args:
            image: Input image as numpy array
            prediction_result: YOLO prediction result
            format: Image format ('PNG', 'JPEG')
            **kwargs: Additional arguments for visualization
            
        Returns:
            Base64 encoded image string
        """
        # Create annotated image using OpenCV
        annotated_image = self.plot_segmentation_opencv(image, prediction_result, **kwargs)
        
        # Convert to PIL Image
        if annotated_image.shape[2] == 3:  # RGB
            pil_image = Image.fromarray(annotated_image)
        else:  # BGR
            rgb_image = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_image)
        
        # Convert to base64
        buffer = io.BytesIO()
        pil_image.save(buffer, format=format)
        buffer.seek(0)
        
        img_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        return f"data:image/{format.lower()};base64,{img_base64}"
    
    def create_side_by_side_comparison(
        self,
        original_image: np.ndarray,
        prediction_result: Dict,
        figsize: Tuple[int, int] = (16, 8)
    ) -> plt.Figure:
        """
        Create side-by-side comparison of original and annotated images
        
        Args:
            original_image: Original input image
            prediction_result: YOLO prediction result
            figsize: Figure size
            
        Returns:
            matplotlib Figure object with side-by-side comparison
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Original image
        if original_image.shape[2] == 3:
            ax1.imshow(original_image)
        else:
            ax1.imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
        ax1.set_title("Original Image", fontsize=14, fontweight='bold')
        ax1.axis('off')
        
        # Annotated image
        annotated_image = self.plot_segmentation_opencv(original_image, prediction_result)
        if annotated_image.shape[2] == 3:
            ax2.imshow(annotated_image)
        else:
            ax2.imshow(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB))
        
        metadata = prediction_result.get("metadata", {})
        title = f"Segmentation Results ({metadata.get('num_detections', 0)} detections)"
        ax2.set_title(title, fontsize=14, fontweight='bold')
        ax2.axis('off')
        
        plt.tight_layout()
        return fig


# Global visualizer instance
visualizer = SegmentationVisualizer()