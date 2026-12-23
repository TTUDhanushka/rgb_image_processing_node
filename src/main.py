#! /usr/bin/env python3

# Author:       Dhanushka Liyanage
# Date created: 2025-01-05
# Description:  Read Image topics and run semantic segmentation.

from sensor_msgs.msg import Image, CompressedImage
import rclpy
from rclpy.node import Node
from cv_bridge import CvBridge, CvBridgeError
import cv2
import numpy as np
import sys
from threading import Thread, Lock, Event
from queue import Queue
from segmentation import RgbSegmentation

class Publisher(Node):
    def __init__():
        super().__init__('rgb_image_processing_node')


    def pixel_to_geo_coords(self, classification_img):
        image_width, image_height = 1024, 512
        focal_length = 1000  # Focal length in pixels

        principal_point = (image_width / 2, image_height / 2)  # Principal point (cx, cy)

    # Listen to ROS image topics
    def cam1_callback(self, data, rgb_segmenter, publisher):
        bridge = CvBridge()

        PREVIEW_HEIGHT, PREVIEW_WIDTH = 280, 560

        rospy.loginfo("Receiving video frames")

        # current_frame = bridge.imgmsg_to_cv2(data)
        current_frame = bridge.compressed_imgmsg_to_cv2(data, desired_encoding='bgr8')

        # Get semantic segmentation
        result = rgb_segmenter.predict(current_frame)
        print(f"Callback img {result.shape} and type {result.dtype}")

        # OpenCV treats image in BGR color combination. Converting RGB to BGR for display.
        result = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
        scaled_image = cv2.resize(result, (PREVIEW_WIDTH, PREVIEW_HEIGHT))

        _, compressed_img = cv2.imencode('.jpg', scaled_image)

        # Formulate compressed image message
        msg = CompressedImage()
        msg.header.stamp = rospy.Time.now()
        msg.format = "jpeg"
        msg.data = np.array(compressed_img).tobytes()

        # Publish the image result
        publisher.publish(msg)

        # cv2.imshow("Result", result)
        # # Generate shape files

        # # Publish to another ROS topic
        # cv2.waitKey(1)
        rospy.sleep(1)

    def cam2_callback(self, data, rgb_segmenter, publisher):
        bridge = CvBridge()

        PREVIEW_HEIGHT, PREVIEW_WIDTH = 280, 560

        rospy.loginfo("Receiving video frames")

        # current_frame = bridge.imgmsg_to_cv2(data)
        current_frame = bridge.compressed_imgmsg_to_cv2(data, desired_encoding='bgr8')

        # Get semantic segmentation
        result = rgb_segmenter.predict(current_frame)
        print(f"Callback img {result.shape} and type {result.dtype}")

        # OpenCV treats image in BGR color combination. Converting RGB to BGR for display.
        result = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
        scaled_image = cv2.resize(result, (PREVIEW_WIDTH, PREVIEW_HEIGHT))

        _, compressed_img = cv2.imencode('.jpg', scaled_image)

        # Formulate compressed image message
        msg = CompressedImage()
        msg.header.stamp = rospy.Time.now()
        msg.format = "jpeg"
        msg.data = np.array(compressed_img).tobytes()

        # Publish the image result
        publisher.Publish(msg)

        # cv2.imshow("Result", result)
        # # Generate shape files

        # # Publish to another ROS topic
        # cv2.waitKey(1)
        rospy.sleep(1)

def main():
    # ROS Node
    rclpy.init()

    rgb_image_topics = {'left_camera': '/cam1_image',
                        'right_camera': '/cam2_image'}

    # Results publishing topics
    cam1_classification_preview_pub = rospy.Publisher('/cam1_seg_preview', CompressedImage, queue_size=10)
    cam2_classification_preview_pub = rospy.Publisher('/cam2_seg_preview', CompressedImage, queue_size=10)

    rgb_segmenter = RgbSegmentation()
    rgb_segmenter.load_saved_model()

    # topics sub
    left_cam_subscriber = rospy.Subscriber('cam1_image',
                                            CompressedImage, lambda data: cam1_callback(data, rgb_segmenter, cam1_classification_preview_pub))

    # right_cam_subscriber = rospy.Subscriber('cam2_image',
    #                                         CompressedImage, lambda data: cam2_callback(data, rgb_segmenter, cam2_classification_preview_pub))

    try:

        rospy.spin()
    except KeyboardInterrupt:
        _stop_event.set()

        print(f'Shutting down!')

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
