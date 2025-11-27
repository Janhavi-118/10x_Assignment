import os
import cv2
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image
import matplotlib.pyplot as plt

def read_depth_bag(bag_path):
    storage_options = rosbag2_py.StorageOptions(uri=bag_path, storage_id='sqlite3')
    converter_options = rosbag2_py.ConverterOptions('', '')
    reader = rosbag2_py.SequentialReader()
    reader.open(storage_options, converter_options)
    
    depth_frames = []
    while reader.has_next():
        topic, data, t = reader.read_next()
        if topic == '/depth':
            msg = deserialize_message(data, Image)
            depth = np.frombuffer(msg.data, dtype=np.uint16).astype(np.float32) / 1000.0
            depth = depth.reshape(msg.height, msg.width)
            depth_frames.append(depth)
    return depth_frames

if __name__ == "__main__":
    os.makedirs('depth_images', exist_ok=True)
    frames = read_depth_bag("depth")
    print(f"Total depth frames: {len(frames)}")

    for i, depth in enumerate(frames):
        # Normalize depth for visualization
        depth_vis = (depth - depth.min()) / (depth.max() - depth.min())
        depth_vis = (depth_vis * 255).astype(np.uint8)
        
        # Apply a colormap for better visual contrast
        depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_PLASMA)
        
        filename = f"depth_images/frame_{i+1}.png"
        cv2.imwrite(filename, depth_color)
        print(f"Saved {filename}")
