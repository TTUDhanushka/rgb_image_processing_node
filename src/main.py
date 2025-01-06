#! /usr/bin/env python3

# Author:       Dhanushka Liyanage
# Date created: 2025-01-05
# Description:  Read rtsp camera streams from RGB cameras and publish images into Image topics.

from sensor_msgs.msg import Image
import rospy
from cv_bridge import CvBridge, CvBridgeError
import cv2
import numpy as np
import sys
from threading import Thread, Lock, Event
from queue import Queue

# Listen to ROS image topics
def callback(data):
    bridge = CvBridge()

    rospy.loginfo("Receiving video frames")

    current_frame = bridge.imgmsg_to_cv2(data)

    cv2.imshow("camera", current_frame)

    cv2.waitKey(1)


# Then run NN classifier

# Generate shape files

# Publish to another ROS topic




def main():
    # ROS Node
    rospy.init_node('rgb_img_processing_node', anonymous=False)

    rgb_image_topics = {'left_camera': '/cam1_image',
                        'right_camera': '/cam2_image'}


    # topics sub
    left_cam_subscriber = rospy.Subscriber('cam1_image',
                                            Image,
                                            callback)

    try:

        rospy.spin()
    except KeyboardInterrupt:
        _stop_event.set()

        print(f'Shutting down!')

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
