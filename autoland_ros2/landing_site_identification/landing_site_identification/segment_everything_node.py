import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Header
from cv_bridge import CvBridge
import cv2
import os
import numpy as np
import onnxruntime as ort
from ament_index_python.packages import get_package_share_directory

class SegmentEverythingNode(Node):
    def __init__(self):
        super().__init__('segment_everything_node')
        self.declare_parameter('onnx_model_path', 'segment_everything_vit_b.onnx')
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('segmentation_topic', '/segmentation_mask')

        self.model_path = os.path.join(get_package_share_directory('landing_site_identification'),'config', self.get_parameter('onnx_model_path').get_parameter_value().string_value)
        self.image_topic = self.get_parameter('image_topic').get_parameter_value().string_value
        self.segmentation_topic = self.get_parameter('segmentation_topic').get_parameter_value().string_value

        self.bridge = CvBridge()
        self.session = ort.InferenceSession(self.model_path)
        
        model_inputs = self.session.get_inputs()
        self.input_names = [model_inputs[i].name for i in range(len(model_inputs))]
        self.input_shape = model_inputs[0].shape
        self.input_height = self.input_shape[2]
        self.input_width = self.input_shape[3]
        self.get_logger().info(f"Model loaded with input shape: {self.input_shape}, height: {self.input_height}, width: {self.input_width}")

        self.get_logger().info(f"Input names: {self.input_names}")
        self.subscription = self.create_subscription( 
            Image,
            self.image_topic,
            self.image_callback,
            10
        )
        self.publisher = self.create_publisher(Image, self.segmentation_topic, 10)
        self.get_logger().info(f"SegmentEverythingNode started. Listening on {self.image_topic}")

    def preprocess(self, cv_image):
        # Example preprocessing, adjust as needed for your model
        # img = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
        img = cv2.resize(cv_image, (256, 256))
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, axis=0)
        return img

    def postprocess(self, mask):
        mask = mask.squeeze()
        mask = (mask > 0.5).astype(np.uint8) * 255
        mask = cv2.resize(mask, (640, 480))  # Resize to original image size if needed
        return mask

    def infer(self, input_tensor):
        outputs = self.session.run(None, {self.session.get_inputs()[0].name: input_tensor})
        return outputs

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            input_tensor = self.preprocess(cv_image)
            # Prepare dummy or default values for required model inputs
            inputs = self.session.get_inputs()

            
            
            
            ort_input = self.generate_inputs(cv_image)
            
            
            ort_outs = self.session.run(None, ort_input)
            mask = self.postprocess(ort_outs[0])
            mask_msg = self.bridge.cv2_to_imgmsg(mask, encoding='mono8')
            mask_msg.header = msg.header
            self.publisher.publish(mask_msg)
        except Exception as e:
            self.get_logger().error(f"Error in image_callback: {e}")

    def generate_inputs(self, cv_image):
        dict_input = dict()
        dict_input['orig_im_size'] = np.array([cv_image.shape[0], cv_image.shape[1]]).astype(np.int64).reshape(1, 2)
        dict_input['mask_input'] = np.zeros((1, 1, 256, 256), dtype=np.float32)
        dict_input['has_mask_input'] = np.array([0]).astype(np.int64)
        dict_input['point_coords'] = np.zeros((1, 1, 2), dtype=np.float32)
        dict_input['input_tensor'] = self.preprocess(cv_image)
        return dict_input

def main(args=None):
    rclpy.init(args=args)
    node = SegmentEverythingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()