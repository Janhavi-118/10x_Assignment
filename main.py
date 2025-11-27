#!/usr/bin/env python3
import numpy as np
import pandas as pd
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image
from sklearn.linear_model import RANSACRegressor
from sklearn.decomposition import PCA
import cv2
import os

def read_depth_bag(bag_path):
    print(f"Reading from: {bag_path}")
    storage_options = rosbag2_py.StorageOptions(uri=bag_path, storage_id='sqlite3')
    converter_options = rosbag2_py.ConverterOptions('', '')
    reader = rosbag2_py.SequentialReader()
    reader.open(storage_options, converter_options)
    
    depth_frames = []
    while reader.has_next():
        topic, data, t = reader.read_next()
        if topic == '/depth':
            msg = deserialize_message(data, Image)
            if msg.encoding == '16UC1':
                depth = np.frombuffer(msg.data, dtype=np.uint16).astype(np.float32) / 1000.0
                depth = depth.reshape(msg.height, msg.width)
            depth_frames.append((t, depth))
    print(f"Total depth frames: {len(depth_frames)}")
    return depth_frames

def depth_to_points(depth):
    h, w = depth.shape
    i, j = np.indices((h, w))
    z = depth
    
    fx, fy = 525.0, 525.0
    cx, cy = 320.0, 240.0
    
    x = (j - cx) * z / fx
    y = (i - cy) * z / fy
    
    mask = (z > 0.1) & (z < 5.0)
    points = np.stack([x, y, z], axis=-1)
    return points[mask], mask

def fit_plane(points):
    """
    Fit plane using RANSAC + PCA.
    Normal is eigenvector with smallest variance,
    flipped to face the camera (positive dot with cam_axis).
    """
    if len(points) < 50:
        return np.array([0, 0, 1]), 0, np.array([])
    
    ransac = RANSACRegressor(random_state=42, max_trials=100)
    ransac.fit(points[:, :2], points[:, 2])
    inlier_mask = ransac.inlier_mask_
    plane_points = points[inlier_mask]
    
    if len(plane_points) < 20:
        return np.array([0, 0, 1]), 0, np.array([])
    
    pca = PCA(n_components=3)
    pca.fit(plane_points)

    normal = pca.components_[-1]
    normal /= np.linalg.norm(normal)

    if np.dot(normal, cam_axis) < 0:
        normal = -normal
    
    return normal, len(plane_points), inlier_mask

def create_visualization(depth, normal, signed_angle, area, frame_num,
                         inlier_mask, valid_mask):
    depth_vis = np.nan_to_num(depth)
    depth_norm = (depth_vis - depth_vis.min()) / (depth_vis.max() - depth_vis.min() + 1e-6)
    depth_norm = (depth_norm * 255).astype(np.uint8)
    
    depth_color = cv2.applyColorMap(depth_norm, cv2.COLORMAP_PLASMA)
    overlay = depth_color.copy()
    
    plane_mask = np.zeros(depth.shape, dtype=bool)
    if isinstance(inlier_mask, np.ndarray) and len(inlier_mask) > 0:
        valid_indices = np.where(valid_mask)
        count = 0
        for vi in range(valid_indices[0].shape[0]):
            if count < len(inlier_mask) and inlier_mask[count]:
                y = valid_indices[0][vi]
                x = valid_indices[1][vi]
                plane_mask[y, x] = True
            count += 1
    
    overlay[plane_mask] = [0, 255, 0]
    
    cv2.putText(overlay, f"Frame {frame_num}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
    cv2.putText(overlay, f"Angle: {signed_angle:.1f}°", (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    cv2.putText(overlay, f"Area: {area:.3f}m²", (20, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    cv2.putText(overlay,
                f"Normal: [{normal[0]:.2f},{normal[1]:.2f},{normal[2]:.2f}]",
                (20, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    
    return overlay

if __name__ == "__main__":
    frames = read_depth_bag("depth")
    os.makedirs('frame_analysis', exist_ok=True)
    
    global cam_axis
    cam_axis = np.array([0, 0, 1])
    
    frame_data = []      # store per-frame info
    normals = []
    face_centers = []
    
    print("\n" + "="*60)
    print("PROCESSING FRAMES (PLANE FITTING)")
    print("="*60)
    
    for i, (t, depth) in enumerate(frames):
        pts, valid_mask = depth_to_points(depth)
        normal, inliers, inlier_mask = fit_plane(pts)

        # store normal
        normals.append(normal)

        # centroid of this face (for rotation-axis PCA)
        center = None
        if isinstance(inlier_mask, np.ndarray) and len(inlier_mask) > 0:
            plane_points = pts[inlier_mask]
            if plane_points.shape[0] > 0:
                center = plane_points.mean(axis=0)
                face_centers.append(center)

        # crude area estimate as before
        area = inliers * 0.0001

        frame_data.append({
            "depth": depth,
            "valid_mask": valid_mask,
            "inlier_mask": inlier_mask,
            "normal": normal,
            "area": area
        })

        print(f"Frame {i+1}: normal={normal}, area={area:.4f} m²")

    normals = np.array(normals)

    print("\nEstimating rotation axis from face centers using PCA...")
    if len(face_centers) >= 3:
        centers = np.array(face_centers)  # (N_frames, 3)
        pca_axis = PCA(n_components=3)
        pca_axis.fit(centers)
        rotation_axis = pca_axis.components_[-1]
        rotation_axis /= np.linalg.norm(rotation_axis)
        # make direction roughly +X for consistency
        if rotation_axis[0] < 0:
            rotation_axis = -rotation_axis
    else:
        rotation_axis = np.array([1.0, 0.0, 0.0])
        print("Warning: not enough centers to robustly estimate axis; using fallback.")

    print(f"Estimated Rotation Axis (camera frame): {rotation_axis}")

    cam_axis = np.array([0, 0, 1])

    # unsigned angles (0–180)
    unsigned_angles = []
    for n in normals:
        c = np.clip(np.dot(n, cam_axis), -1.0, 1.0)
        unsigned_angles.append(np.degrees(np.arccos(c)))
    unsigned_angles = np.array(unsigned_angles)

    # choose reference normal as one with smallest unsigned angle (most frontal)
    ref_idx = int(np.argmin(unsigned_angles))
    ref_normal = normals[ref_idx]
    print(f"Reference frame for 0° (closest to frontal): Frame {ref_idx+1}")

    signed_angles = []
    for idx, n in enumerate(normals):
        # unsigned angle
        theta = unsigned_angles[idx]

        # sign from rotation axis and cross(ref, n)
        cross_vec = np.cross(ref_normal, n)
        dot_val = np.dot(rotation_axis, cross_vec)
        if np.linalg.norm(cross_vec) < 1e-6:
            sgn = 0.0   # essentially same orientation as reference
        else:
            sgn = np.sign(dot_val)

        signed_angle = sgn * theta
        signed_angles.append(signed_angle)

    signed_angles = np.array(signed_angles)

    print("\n" + "="*60)
    print("SAVING VISUALIZATIONS AND RESULTS (SIGNED ANGLES)")
    print("="*60)

    results_rows = []
    for i, fd in enumerate(frame_data):
        depth = fd["depth"]
        valid_mask = fd["valid_mask"]
        inlier_mask = fd["inlier_mask"]
        normal = fd["normal"]
        area = fd["area"]
        signed_angle = signed_angles[i]

        overlay = create_visualization(depth, normal, signed_angle,
                                       area, i+1, inlier_mask, valid_mask)
        filename = f"frame_analysis/frame_{i+1}_analysis.png"
        cv2.imwrite(filename, overlay)
        print(f"Frame {i+1}: angle={signed_angle:.1f}°, area={area:.4f}m² → {filename}")

        results_rows.append([i+1, signed_angle, area])

    df = pd.DataFrame(results_rows,
                      columns=['Image', 'Signed_Normal_Angle_deg', 'Visible_Area_m2'])
    df.to_csv('results.csv', index=False)

    np.savetxt('axis.txt', rotation_axis)

    print("\n" + "="*60)
    print(" FINAL RESULTS (SIGNED ANGLES)")
    print("="*60)
    print(df)
    print(f"Estimated Rotation Axis (camera frame): {rotation_axis}")
