# DetectionResult.msg
std_msgs/Header header
# Raw input image
sensor_msgs/Image raw_image

string model_name

# Mask image (e.g., segmentation mask)  
sensor_msgs/Image[] mask_images

# Inference time in milliseconds
float32 inference_time_ms



# Detected Objects
vision_msgs/BoundingBox2D[] detected_objects

# Confidence scores for each detected object
float32[] confidence_scores


# Diagnostic information
diagnostic_msgs/DiagnosticArray jtop_info