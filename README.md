# Cuboid Rotation Estimation from Depth Images

This project estimates the orientation and rotation of a 3D cuboidal object using only depth images from a fixed camera. The algorithm computes:

- The normal angle of the largest visible face of the cuboid at each frame
- The visible area of that face
- The 3D axis of rotation in the camera coordinate frame

All computations are performed using geometric methods, RANSAC-based plane fitting, and PCA.

---

## Project Structure

.
├── main.py                  # Main Python script
├── results.csv              # Per-frame angles and visible areas
├── axis.txt                 # Estimated axis of rotation (camera frame)
├── frame_analysis/          # Output visualization images
├── depth/                   # ROS bag containing depth images
├── Approach_Document.pdf   # Algorithm and methodology description
└── README.md                # This file

---

## Requirements

This project is designed to run inside a Docker container with ROS2 support. The key dependencies include:

- Python 3
- NumPy
- OpenCV
- scikit-learn
- pandas
- rosbag2_py
- rclpy

If you are running this outside Docker, make sure all dependencies are installed.

---

## How to Run

1. Place the ROS bag folder named `depth` in the project directory.
2. Run the main script:

python3 main.py

3. After execution, the following files will be generated automatically:

- `results.csv` — table of per-frame signed normal angles and visible areas
- `axis.txt` — estimated axis of rotation in the camera frame
- `frame_analysis/*.png` — visualization images with detected face overlays

---

## Output Visualization (Green Face Detection)

Below are example overlay results showing the detected cuboid face and computed values.

<div align="center">
  <img src="depth_images/frame_4.png" width="45%">
  <img src="frame_analysis/frame_4_analysis.png" width="45%">
</div>


---

## Method Summary

- Depth images are converted to 3D point clouds using a pinhole camera model.
- The largest visible planar face is detected using RANSAC.
- The face normal is computed using PCA.
- Normal angles are computed relative to the camera axis.
- The cuboid rotation axis is estimated using PCA on the trajectory of face centroids.
- Signed angles are computed to distinguish rotation direction.

Full details are provided in `10x_Approach.pdf`.

---

