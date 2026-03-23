# 3D-vision-Toolkit 🛠️

A collection of professional utility scripts and tools for 3D Computer Vision tasks, including point cloud alignment, annotation, dataset reconstruction, and visualization.

## 📋 Features & Tools

This toolkit contains several specialized scripts designed for different 3D vision workflows:

| Script Name | Description |
| :--- | :--- |
| `align_scene.py` | **Scene Alignment**: Aligns point clouds from arbitrary coordinate systems back to the canonical spatial coordinate system. Ensures the ground plane and walls are perfectly parallel to the coordinate axes. |
| `annotate_bbox.py` | **3D Annotation**: A lightweight and efficient tool for fast 3D Bounding Box (BBox) annotation. |
| `ca1m_detection_viewer&selector.py` | **Dataset Inspector**: Specifically for the CA1M dataset. It allows users to quickly browse, compare, and select detection results from different methods to provide materials for visualization. |
| `reconstruct_Bonn_scenes.py` | **Scene Reconstruction**: A specialized pipeline for reconstructing scenes specifically from the Bonn dataset. |
| `rotate_gravity_90.py` | **Point Cloud Rotation**: Rotates 3D point clouds by a predefined angle (e.g., 90 degrees) relative to the gravity direction. |
| `search_pc_obbes.py` | **BBox Generation**: Automatically generates corresponding 3D Bounding Boxes within semantic 3D point clouds. |
| `vis_BoxConers_pkl.py` | **BBox Visualizer**: Converts 3D Box 8-corner coordinates (stored in `.pkl` files) into point clouds and mesh formats for intuitive visualization. |


## 🙏 Acknowledgments

This toolkit includes code, logic, or inspiration adapted from the following excellent open-source projects. Heartfelt thanks to the original authors for their contributions to the 3D vision community:

- **[WildGS-SLAM](https://github.com/GradientSpaces/WildGS-SLAM)** by **GradientSpaces**: Some reconstruction and scene handling logic in this toolkit is inspired by or adapted from this high-quality SLAM implementation.
- **[Zhirui Gao](https://github.com/zhirui-gao)**: Several core utility functions and visualization tools are based on their repositories. 

Their work has significantly accelerated the development of these tools!
