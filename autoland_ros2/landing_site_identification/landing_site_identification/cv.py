import numpy as np
import cv2
from typing import Tuple, Union, Optional


def estimate_depth_from_rgb(image: np.ndarray) -> np.ndarray:
    """
    Estimate a depth map from an RGB image.
    
    This is a simplified approach. For production use, consider:
    - MiDaS (https://github.com/isl-org/MiDaS)
    - DPT (Dense Prediction Transformers)
    - Other deep learning-based depth estimation models
    
    Args:
        image: RGB image as numpy array
        
    Returns:
        Estimated depth map
    """
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    # Apply Sobel operators to get gradients
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    
    # Simple depth estimation based on gradient magnitude
    # This is a very basic approximation - real applications should use ML-based methods
    depth = np.sqrt(grad_x**2 + grad_y**2)
    
    # Normalize depth to 0-1 range
    depth = cv2.normalize(depth, None, 0, 1, cv2.NORM_MINMAX)
    
    # Apply Gaussian blur to smooth the depth map
    depth = cv2.GaussianBlur(depth, (5, 5), 0)
    
    return depth


def calculate_surface_normals(depth_map: np.ndarray) -> np.ndarray:
    """
    Calculate surface normals from a depth map.
    
    Args:
        depth_map: Depth map as numpy array
        
    Returns:
        Surface normals as (H, W, 3) array where each pixel contains [nx, ny, nz]
    """
    # Get image dimensions
    h, w = depth_map.shape
    
    # Calculate gradients
    grad_x = cv2.Sobel(depth_map, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(depth_map, cv2.CV_64F, 0, 1, ksize=3)
    
    # Initialize normal map
    normals = np.zeros((h, w, 3), dtype=np.float64)
    
    # Set normal components
    # The normal vector is (-dz/dx, -dz/dy, 1) normalized
    normals[:, :, 0] = -grad_x
    normals[:, :, 1] = -grad_y
    normals[:, :, 2] = 1.0
    
    # Normalize vectors
    norm = np.sqrt(np.sum(normals**2, axis=2))
    norm = np.maximum(norm, 1e-10)  # Avoid division by zero
    
    normals[:, :, 0] /= norm
    normals[:, :, 1] /= norm
    normals[:, :, 2] /= norm
    
    return normals


def calculate_steepness_score(
    image: np.ndarray,
    box: Union[Tuple[int, int, int, int], None] = None,
    normalize: bool = True
) -> float:
    """
    Calculate the steepness score based on surface normals.
    
    Args:
        image: RGB image as numpy array
        box: Region of interest as (x, y, width, height). If None, use entire image.
        normalize: Whether to normalize the score between 0 and 1
        
    Returns:
        Steepness score (higher values indicate steeper regions)
    """
    # Estimate depth map
    depth_map = estimate_depth_from_rgb(image)
    
    # Extract region of interest
    if box is not None:
        x, y, w, h = box
        depth_roi = depth_map[y:y+h, x:x+w]
    else:
        depth_roi = depth_map
    
    # Calculate surface normals
    normals = calculate_surface_normals(depth_roi)
    
    # Define "up" vector (assuming z-axis is up)
    up_vector = np.array([0, 0, 1])
    
    # Calculate dot product between normals and up vector
    # This gives the cosine of the angle between the normal and up vector
    dot_products = normals[:, :, 2]  # z-component is the dot product with [0,0,1]
    
    # Convert to angles in degrees (0° is flat, 90° is vertical)
    angles = np.arccos(np.clip(dot_products, -1.0, 1.0)) * (180.0 / np.pi)
    
    # Calculate steepness score (mean angle)
    steepness_score = np.mean(angles)
    
    # Normalize if requested
    if normalize:
        # Normalize to 0-1 range (0 is flat, 1 is vertical)
        steepness_score = steepness_score / 90.0
    
    return steepness_score

def visualize_steepness(
    image: np.ndarray,
    box_size: int = 32,
    stride: int = 16,
    threshold: float = 0.5
) -> np.ndarray:
    """
    Visualize steepness across the image using a sliding window approach.
    
    Args:
        image: RGB image as numpy array
        box_size: Size of the sliding window
        stride: Step size for the sliding window
        threshold: Steepness threshold (regions with score above this are considered steep)
        
    Returns:
        Visualization image with steep regions highlighted
    """
    result = image.copy()
    h, w = image.shape[:2]
    
    # Calculate depth map once for the entire image
    depth_map = estimate_depth_from_rgb(image)
    normals = calculate_surface_normals(depth_map)
    
    # Visualize normals as RGB
    normal_vis = (normals + 1) / 2 * 255
    normal_vis = normal_vis.astype(np.uint8)
    
    # Define "up" vector
    up_vector = np.array([0, 0, 1])
    
    # Calculate dot product between normals and up vector
    dot_products = normals[:, :, 2]
    
    # Convert to angles in degrees
    angles = np.arccos(np.clip(dot_products, -1.0, 1.0)) * (180.0 / np.pi)
    
    # Normalize angles to 0-1
    steepness = angles / 90.0
    
    for y in range(0, h - box_size + 1, stride):
        for x in range(0, w - box_size + 1, stride):
            # Calculate average steepness in the box
            box_steepness = np.mean(steepness[y:y+box_size, x:x+box_size])
            
            # Draw rectangle with color based on steepness
            if box_steepness > threshold:
                # Red for steep regions
                color = (255, 0, 0)
                thickness = 2
            else:
                # Green for flat regions
                color = (0, 255, 0)
                thickness = 1
                
            cv2.rectangle(result, (x, y), (x + box_size, y + box_size), color, thickness)
            
            # Display the score
            cv2.putText(result, f"{box_steepness:.2f}", (x, y-5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    
    return result, normal_vis

def calculate_flatness_score(
    image: np.ndarray, 
    box: Union[Tuple[int, int, int, int], None] = None,
    method: str = "sobel",
    normalize: bool = True
) -> float:
    """
    Calculate the flatness score of an image region based on gradient analysis.
    
    Args:
        image: RGB or grayscale image as numpy array
        box: Region of interest as (x, y, width, height). If None, use entire image.
        method: Gradient calculation method ('sobel', 'scharr', or 'laplacian')
        normalize: Whether to normalize the score between 0 and 1
        
    Returns:
        Flatness score (lower values indicate flatter regions)
    """
    # Convert to grayscale if RGB
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()
    
    # Extract region of interest
    if box is not None:
        x, y, w, h = box
        roi = gray[y:y+h, x:x+w]
    else:
        roi = gray
    
    # Calculate gradients based on selected method
    if method == "sobel":
        grad_x = cv2.Sobel(roi, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(roi, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
    elif method == "scharr":
        grad_x = cv2.Scharr(roi, cv2.CV_64F, 1, 0)
        grad_y = cv2.Scharr(roi, cv2.CV_64F, 0, 1)
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
    elif method == "laplacian":
        magnitude = np.abs(cv2.Laplacian(roi, cv2.CV_64F))
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Calculate flatness score (mean gradient magnitude)
    flatness_score = np.mean(magnitude)
    
    # Normalize if requested
    if normalize and flatness_score > 0:
        # Apply sigmoid-like normalization to get values between 0 and 1
        flatness_score = 2 / (1 + np.exp(0.1 * flatness_score)) - 1
        # Invert so that 1 means completely flat
        flatness_score = 1 - flatness_score
    
    return flatness_score

def visualize_flatness(
    image: np.ndarray,
    box_size: int = 32,
    stride: int = 16,
    threshold: float = 0.8,
    method: str = "sobel"
) -> np.ndarray:
    """
    Visualize flatness across the image using a sliding window approach.
    
    Args:
        image: RGB image as numpy array
        box_size: Size of the sliding window
        stride: Step size for the sliding window
        threshold: Flatness threshold (regions with score above this are considered flat)
        method: Gradient calculation method
        
    Returns:
        Visualization image with flat regions highlighted
    """
    result = image.copy()
    h, w = image.shape[:2]
    
    for y in range(0, h - box_size + 1, stride):
        for x in range(0, w - box_size + 1, stride):
            box = (x, y, box_size, box_size)
            score = calculate_flatness_score(image, box, method=method)
            
            # Draw rectangle with color based on flatness
            if score > threshold:
                # Green for flat regions
                color = (0, 255, 0)
                thickness = 2
            else:
                # Red for non-flat regions
                color = (255, 0, 0)
                thickness = 1
                
            cv2.rectangle(result, (x, y), (x + box_size, y + box_size), color, thickness)
            
            # Optionally display the score
            cv2.putText(result, f"{score:.2f}", (x, y-5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    
    return result

if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description="Calculate image flatness score")
    parser.add_argument("image_path", help="Path to the input image")
    parser.add_argument("--box", type=int, nargs=4, help="Region of interest (x y width height)")
    parser.add_argument("--method", choices=["sobel", "scharr", "laplacian"], default="sobel",
                        help="Gradient calculation method")
    parser.add_argument("--visualize", action="store_true", help="Visualize flatness across the image")
    parser.add_argument("--box_size", type=int, default=32, help="Box size for visualization")
    parser.add_argument("--stride", type=int, default=16, help="Stride for visualization")
    parser.add_argument("--threshold", type=float, default=0.8, help="Flatness threshold")
    
    args = parser.parse_args()
    
    # Load image
    image = cv2.imread(args.image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    if args.visualize:
        result = visualize_flatness(
            image, 
            box_size=args.box_size, 
            stride=args.stride,
            threshold=args.threshold,
            method=args.method
        )
        
        # Display result
        result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
        cv2.imshow("Flatness Analysis", result_bgr)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        # Save result
        cv2.imwrite("flatness_analysis.jpg", result_bgr)
        print(f"Visualization saved as flatness_analysis.jpg")
    else:
        # Calculate flatness for a specific region or the entire image
        box = tuple(args.box) if args.box else None
        score = calculate_flatness_score(image, box, method=args.method)
        
        if box:
            print(f"Flatness score for region {box}: {score:.4f}")
        else:
            print(f"Flatness score for entire image: {score:.4f}")