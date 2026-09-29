"""
converts DetectionResult messages to CSV and saves images
"""
import rclpy
from rclpy.node import Node
from autoland_interfaces.msg import DetectionResult
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from cv_bridge import CvBridge
import csv
import os
import cv2
import numpy as np
from datetime import datetime
import traceback
class DetectionResultLogger(Node):
    def __init__(self, topic_name, csv_path, image_dir):
        super().__init__('detection_result_logger')
        self.subscription = self.create_subscription(
            DetectionResult,
            topic_name,
            self.listener_callback,
            10
        )
        self.csv_path = csv_path
        self.image_dir = image_dir
        os.makedirs(self.image_dir, exist_ok=True)
        self.message_count = 0
        self.csv_file = open(self.csv_path, 'w', newline='')
        self.csv_writer = None

    def save_diagnostic_data(self, msg:DiagnosticArray,inference_time_ms=None):
        try:
            if self.csv_writer is None:
                fieldnames = ['timestamp','inference_time', 'level', 'name', 'message', 'hardware_id']
                for status in msg.status:
                    for kv in status.values:
                        fieldnames.append(f"{status.name}_{kv.key}")
                self.csv_writer = csv.DictWriter(self.csv_file, fieldnames=fieldnames)
                self.csv_writer.writeheader()
            row = {'timestamp': msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9}
            for status in msg.status:
                row.update({
                    'inference_time': inference_time_ms,
                    'level': status.level,
                    'name': status.name,
                    'message': status.message,
                    'hardware_id': status.hardware_id
                })
                for kv in status.values:
                    row[f"{status.name}_{kv.key}"] = kv.value
            self.csv_writer.writerow(row)
            self.csv_file.flush()
        except Exception as e:
            self.get_logger().error(f"Error saving diagnostic data: {e}")
            traceback.print_exc()
            self.csv_file.close()
            
    def save_image(self,cv_image, prefix):
        iterator = self.message_count
        filename = f"{prefix}_{iterator}_{self.message_count:06d}.png"
        filepath = os.path.join(self.image_dir, filename)
        cv2.imwrite(filepath, cv_image)
        
        
    def listener_callback(self, msg: DetectionResult):
        bridge = CvBridge()
        cv_img = []
        img2 = bridge.imgmsg_to_cv2(img_msg=msg.raw_image, desired_encoding="bgr8")
        cv2.cvtColor(img2, cv2.COLOR_BGR2RGB, img2)
        cv_img.append(img2)
        for img in msg.mask_images:
            img2 = bridge.imgmsg_to_cv2(img_msg=img, desired_encoding="bgr8")
            cv2.cvtColor(img2, cv2.COLOR_BGR2RGB, img2)
            cv_img.append(img2)

        for i, img in enumerate(cv_img):
            self.save_image(img, f"detection_{i}")

        self.message_count += 1
        print(f"Received message with inference_time_ms: {msg.inference_time_ms}")
        self.save_diagnostic_data(msg.jtop_info, inference_time_ms=msg.inference_time_ms)

def main():
    import argparse
    rclpy.init()
    parser = argparse.ArgumentParser(description='DetectionResult subscriber logger')
    parser.add_argument('-t', '--topic', type=str, required=True, help='Topic to subscribe to')
    parser.add_argument('-c', '--csv', type=str, required=True, help='CSV output file')
    parser.add_argument('-i', '--image_dir', type=str, required=True, help='Directory to save images')
    args = parser.parse_args()
    node = DetectionResultLogger(args.topic, args.csv, args.image_dir)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.csv_file.close()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
