import cv2
import numpy as np
import torch
from PIL import Image

def preprocess_for_cnn(crop, target_size=(28, 28)):
    """
    Pads a character crop to make it square, resizes it to target_size,
    and converts it to a normalized PyTorch tensor.
    """
    h, w = crop.shape[:2]
    
    # 1. Pad to make it square
    max_dim = max(h, w)
    pad_h = (max_dim - h) // 2
    pad_w = (max_dim - w) // 2
    
    # Add borders to make it square, plus extra padding margin
    margin = int(max_dim * 0.15) # 15% margin
    margin = max(margin, 2)
    
    padded = cv2.copyMakeBorder(
        crop, 
        pad_h + margin, 
        pad_h + margin, 
        pad_w + margin, 
        pad_w + margin, 
        cv2.BORDER_CONSTANT, 
        value=0
    )
    
    # 2. Resize to target size (28x28)
    resized = cv2.resize(padded, target_size, interpolation=cv2.INTER_AREA)
    
    # 3. Convert to normalized PyTorch tensor
    # MNIST/EMNIST are normalized with mean=0.5, std=0.5
    img_tensor = torch.tensor(resized, dtype=torch.float32) / 255.0
    img_tensor = (img_tensor - 0.5) / 0.5
    img_tensor = img_tensor.unsqueeze(0).unsqueeze(0) # Shape: (1, 1, 28, 28)
    
    return img_tensor, resized

def segment_characters(image_path_or_array, min_area=30, min_height=8):
    """
    Reads a word image, segments it into individual character bounding boxes,
    sorts them from left to right, and returns character crop tensors.
    
    Returns:
        segmented_chars: List of dicts, each containing:
            - 'tensor': PyTorch normalized tensor of shape (1, 1, 28, 28)
            - 'bbox': (x, y, w, h) bounding box coordinates
            - 'visual_crop': 28x28 numpy array for visual display
        binarized: Binarized (black background, white characters) image array
        annotated: RGB image with character bounding boxes drawn
    """
    # 1. Read/Convert image to grayscale
    if isinstance(image_path_or_array, str):
        img_bgr = cv2.imread(image_path_or_array)
    else:
        # Assume it's a numpy array (BGR or RGB)
        img_bgr = image_path_or_array.copy()
        if len(img_bgr.shape) == 2:
            img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
            
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # 2. Thresholding (Binarize)
    # We want white characters (255) on a black background (0).
    # Since handwritten text is typically dark ink on light paper, we use binary inversion.
    # Otsu's thresholding automatically calculates the optimal threshold.
    _, thresh = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # 3. Clean up noise using mathematical morphology (dilation/erosion)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
    # 4. Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 5. Extract bounding boxes and filter by noise thresholds
    bboxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        
        # Filter small noisy elements or extremely tiny contours
        if area >= min_area and h >= min_height:
            bboxes.append((x, y, w, h))
            
    # 6. Sort bounding boxes from left to right (reading order)
    bboxes = sorted(bboxes, key=lambda box: box[0])
    
    # 7. Extract, pad, resize and normalize crops
    segmented_chars = []
    annotated = img_bgr.copy()
    
    for idx, (x, y, w, h) in enumerate(bboxes):
        # Extract character crop from the binarized image (white on black background)
        crop = thresh[y:y+h, x:x+w]
        
        # Preprocess for CNN input
        tensor_img, visual_crop = preprocess_for_cnn(crop)
        
        segmented_chars.append({
            'tensor': tensor_img,
            'bbox': (x, y, w, h),
            'visual_crop': visual_crop
        })
        
        # Draw bounding box and index on annotated image
        cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(
            annotated, 
            str(idx + 1), 
            (x, y - 5), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.5, 
            (0, 0, 255), 
            1
        )
        
    return segmented_chars, thresh, annotated
