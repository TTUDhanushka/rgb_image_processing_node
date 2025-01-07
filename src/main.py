#! /usr/bin/env python3

# Author:       Dhanushka Liyanage
# Date created: 2025-01-05
# Description:  Read Image topics and run semantic segmentation.

from sensor_msgs.msg import Image
import rospy
from cv_bridge import CvBridge, CvBridgeError
import cv2
import numpy as np
import sys
from threading import Thread, Lock, Event
from queue import Queue
from segmentation import RgbSegmentation


# Listen to ROS image topics
def callback(data, rgb_segmenter):
    bridge = CvBridge()

    rospy.loginfo("Receiving video frames")

    current_frame = bridge.imgmsg_to_cv2(data)

    # Get semantic segmentation
    result = rgb_segmenter.predict(current_frame)
    print(f"Callback img {result.shape} and type {result.dtype}")

    # OpenCV treats image in BGR color combination. Converting RGB to BGR for display.
    result = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

    cv2.imshow("Result", result)
    # Generate shape files

    # Publish to another ROS topic
    cv2.waitKey(1)


def main():
    # ROS Node
    rospy.init_node('rgb_img_processing_node', anonymous=False)

    rgb_image_topics = {'left_camera': '/cam1_image',
                        'right_camera': '/cam2_image'}

    rgb_segmenter = RgbSegmentation()

    rgb_segmenter.load_saved_model()

    # topics sub
    left_cam_subscriber = rospy.Subscriber('cam1_image',
                                            Image,
                                            callback,
                                            rgb_segmenter,)

    try:

        rospy.spin()
    except KeyboardInterrupt:
        _stop_event.set()

        print(f'Shutting down!')

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
