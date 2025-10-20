#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import PointStamped
from cv_bridge import CvBridge
import cv2
import numpy as np
import os
import math

MODEL_DIR = os.path.expanduser('~/models/mobilenet_ssd')
PROTOTXT = os.path.join(MODEL_DIR, 'MobileNetSSD_deploy.prototxt')
CAFFEMODEL = os.path.join(MODEL_DIR, 'MobileNetSSD_deploy.caffemodel')

fx = 630.4103
fy = 630.2122
cx = 153.76606
cy = 112.97682

ASSUMED_PERSON_HEIGHT = 1.7  # m

CONF_THRESH = 0.5 

class MobileNetPersonDetector(Node):
    def __init__(self):
        super().__init__('mobilenet_person_detector')
        self.bridge = CvBridge()
        self.pub_point = self.create_publisher(PointStamped, '/person_position', 10)
        self.sub_image = self.create_subscription(Image, '/camera/image_raw', self.image_cb, 1)

        # load model
        if not os.path.exists(PROTOTXT) or not os.path.exists(CAFFEMODEL):
            self.get_logger().error(f"Models not found in {MODEL_DIR}")
            raise RuntimeError("Model files missing")

        self.net = cv2.dnn.readNetFromCaffe(PROTOTXT, CAFFEMODEL)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        self.get_logger().info("MobileNet-SSD loaded")

    def image_cb(self, msg: Image):
        try:
            cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f"cv_bridge error: {e}")
            return

        h, w = cv_img.shape[:2]


        blob = cv2.dnn.blobFromImage(cv_img, 0.007843, (300, 300), 127.5)
        self.net.setInput(blob)
        detections = self.net.forward()

        best_conf = 0.0
        best_box = None

        for i in range(detections.shape[2]):
            conf = float(detections[0,0,i,2])
            cls = int(detections[0,0,i,1])
            if cls == 15 and conf > CONF_THRESH:
                box = detections[0,0,i,3:7] * np.array([w, h, w, h])
                if conf > best_conf:
                    best_conf = conf
                    best_box = box.astype(int)

        if best_box is not None:
            x1, y1, x2, y2 = best_box
            pixel_height = max(1, y2 - y1)

            
            Z = fx * ASSUMED_PERSON_HEIGHT / pixel_height  

            u = (x1 + x2) / 2.0
            v = y2  

            X = (u - cx) * Z / fx
            Y = (v - cy) * Z / fy

            p = PointStamped()
            p.header.stamp = self.get_clock().now().to_msg()
            p.header.frame_id = 'camera_link'  
            p.point.x = float(X)
            p.point.y = float(Y)
            p.point.z = float(Z)
            self.pub_point.publish(p)

            self.get_logger().debug(f"Person pos (camera): x={X:.2f}, y={Y:.2f}, z={Z:.2f}, conf={best_conf:.2f}")

def main(args=None):
    rclpy.init(args=args)
    node = MobileNetPersonDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
