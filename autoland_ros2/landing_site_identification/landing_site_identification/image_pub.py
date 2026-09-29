import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import sys

#!/usr/bin/env python3


class ImagePublisher(Node):
    def __init__(self, image_path, topic_name):
        super().__init__('image_publisher')
        self.publisher_ = self.create_publisher(Image, topic_name, 10)
        self.bridge = CvBridge()
        self.image_path = image_path
        self.timer = self.create_timer(1.0, self.publish_image)

    def publish_image(self):
        img = cv2.imread(self.image_path)
        if img is None:
            self.get_logger().error(f"Failed to load image: {self.image_path}")
            return
        msg = self.bridge.cv2_to_imgmsg(img, encoding="bgr8")
        self.publisher_.publish(msg)
        self.get_logger().warn(f"Published image {self.image_path} to topic: {self.publisher_.topic}.")

def main(args=None):
    rclpy.init(args=args)
    if len(sys.argv) < 3:
        print("Usage: image_pub.py <image_path> <topic_name>")
        return
    image_path = sys.argv[1]
    topic_name = sys.argv[2]
    node = ImagePublisher(image_path, topic_name)
    rclpy.spin(node)
    

if __name__ == '__main__':
    main()