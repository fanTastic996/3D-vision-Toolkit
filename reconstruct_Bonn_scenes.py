#!/usr/bin/python
"""
@Acknowledgment: 
A significant portion of the code in this file is originally authored by WildGS-SLAM. 
Huge thanks to the author for their open-source contribution.
Original Author's GitHub: https://github.com/GradientSpaces/WildGS-SLAM
"""


"""
Reconstruct Bonn RGB-D scenes into merged PLY point clouds.

Default behavior reproduces the Bonn/WildGS-SLAM pose handling that produced
correct multi-frame alignment for these sequences:
  1. T_corr = T_ROS.T * T * T_ROS * T_M
  2. T_rel  = inv(T_corr_first) * T_corr
  3. Use T_rel directly when transforming each frame point cloud.
"""

import argparse
import glob
import os
import numpy

from evaluate_rpe import transform44
from generate_registered_pointcloud import generate_pointcloud, write_ply

DEFAULT_DATASET_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dataset"))
DEFAULT_OUTPUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ply_wildgs"))
DEFAULT_DEPTH_SCALE = 5000.0
OFFICIAL_RGB_INTRINSICS = (542.822841, 542.576870, 315.593520, 237.756098)
HARD_CODED_TUM_INTRINSICS = (525.0, 525.0, 319.5, 239.5)
POSE_MODES = (
    "wildgs_bonn",
    "wildgs_bonn_inverse",
    "raw",
    "inverse_raw",
    "inverse_post_tm",
    "inverse_ros_tm",
    "npy_align",
)
INTRINSICS_MODES = (
    "official_rgb",
    "scene_file",
    "hardcoded_tum",
)
T_ROS = numpy.array((
    (-1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
), dtype=numpy.float64)
T_M = numpy.array((
    (1.0157, 0.1828, -0.2389, 0.0113),
    (0.0009, -0.8431, -0.6413, -0.0098),
    (-0.3009, 0.6147, -0.8085, 0.0111),
    (0.0, 0.0, 0.0, 1.0),
), dtype=numpy.float64)


def read_intrinsics(filename):
    rows = []
    file = open(filename)
    for line in file:
        line = line.strip()
        if len(line) == 0 or line[0] == "#":
            continue
        rows.append([float(value) for value in line.replace(",", " ").split()])
    file.close()
    if len(rows) != 3 or [len(row) for row in rows] != [3, 3, 3]:
        raise Exception("Invalid intrinsic matrix in '%s'" % filename)
    return rows[0][0], rows[1][1], rows[0][2], rows[1][2]


def read_associations(filename):
    associations = []
    file = open(filename)
    for line_number, line in enumerate(file, 1):
        line = line.strip()
        if len(line) == 0 or line[0] == "#":
            continue
        parts = line.split()
        if len(parts) != 12:
            raise Exception("Invalid association line %d in '%s'" % (line_number, filename))
        associations.append({
            "rgb_file": parts[1],
            "depth_file": parts[3],
            "pose": [float(value) for value in parts[4:12]],
        })
    file.close()
    return associations


def resolve_scene_dirs(dataset_root, selected_scenes=None):
    if selected_scenes:
        scene_dirs = []
        for scene_name in selected_scenes:
            scene_dir = os.path.join(dataset_root, scene_name)
            if not os.path.isdir(scene_dir):
                raise Exception("Scene '%s' not found under '%s'" % (scene_name, dataset_root))
            scene_dirs.append(scene_dir)
        return scene_dirs

    scene_dirs = [path for path in glob.glob(os.path.join(dataset_root, "rgbd_bonn_*")) if os.path.isdir(path)]
    scene_dirs.sort()
    if len(scene_dirs) == 0:
        raise Exception("No Bonn scenes found under '%s'" % dataset_root)
    return scene_dirs


def correct_pose_bonn(transform):
    return numpy.dot(numpy.dot(numpy.dot(T_ROS.transpose(), transform), T_ROS), T_M)


def resolve_intrinsics(scene_dir, intrinsics_mode):
    if intrinsics_mode == "official_rgb":
        return OFFICIAL_RGB_INTRINSICS
    if intrinsics_mode == "scene_file":
        return read_intrinsics(os.path.join(scene_dir, "K_depth.txt"))
    if intrinsics_mode == "hardcoded_tum":
        return HARD_CODED_TUM_INTRINSICS
    raise Exception("Unsupported intrinsics mode '%s'" % intrinsics_mode)


def prepare_pose_context(selected_associations, pose_mode, **kwargs):
    if pose_mode == "wildgs_bonn" or pose_mode == "wildgs_bonn_inverse":
        corrected_poses = [correct_pose_bonn(transform44(association["pose"])) for association in selected_associations]
        return {
            "corrected_poses": corrected_poses,
            "first_pose_inv": numpy.linalg.inv(corrected_poses[0]),
        }
    if pose_mode == "npy_align":
        return {"npy_poses": kwargs["npy_poses"]}
    return {}


def resolve_transform(association, pose_mode, pose_context, frame_index):
    raw_transform = transform44(association["pose"])

    if pose_mode == "wildgs_bonn":
        return numpy.dot(pose_context["first_pose_inv"], pose_context["corrected_poses"][frame_index])
    if pose_mode == "wildgs_bonn_inverse":
        relative = numpy.dot(pose_context["first_pose_inv"], pose_context["corrected_poses"][frame_index])
        return numpy.linalg.inv(relative)
    if pose_mode == "raw":
        return raw_transform
    if pose_mode == "inverse_raw":
        return numpy.linalg.inv(raw_transform)
    if pose_mode == "inverse_post_tm":
        return numpy.linalg.inv(numpy.dot(raw_transform, T_M))
    if pose_mode == "inverse_ros_tm":
        return numpy.linalg.inv(correct_pose_bonn(raw_transform))
    if pose_mode == "npy_align":
        return pose_context["npy_poses"][frame_index]
    raise Exception("Unsupported pose mode '%s'" % pose_mode)


def reconstruct_scene(scene_dir, output_dir, nth, downsample, depth_scale, pose_mode, intrinsics_mode):
    scene_name = os.path.basename(scene_dir)
    associations = read_associations(os.path.join(scene_dir, "associations.txt"))
    selected_associations = associations[::nth]

    if len(selected_associations) == 0:
        raise Exception("Scene '%s' has no frames after applying --nth %d" % (scene_name, nth))

    fx, fy, cx, cy = resolve_intrinsics(scene_dir, intrinsics_mode)

    npy_kwargs = {}
    if pose_mode == "npy_align":
        npy_file = os.path.join(scene_dir, "all_poses.npy")
        all_npy_poses = numpy.load(npy_file)
        # select every nth frame to match selected_associations
        npy_kwargs["npy_poses"] = all_npy_poses[::nth]

    pose_context = prepare_pose_context(selected_associations, pose_mode, **npy_kwargs)

    output_file = os.path.join(output_dir, "%s.ply" % scene_name)
    all_points = []

    print("Reconstructing %s with %d/%d frames (pose_mode=%s, intrinsics_mode=%s, fx=%f, fy=%f, cx=%f, cy=%f, depth_scale=%f)" % (
        scene_name,
        len(selected_associations),
        len(associations),
        pose_mode,
        intrinsics_mode,
        fx,
        fy,
        cx,
        cy,
        depth_scale,
    ))

    for frame_index, association in enumerate(selected_associations, 1):
        rgb_file = os.path.join(scene_dir, association["rgb_file"])
        depth_file = os.path.join(scene_dir, association["depth_file"])
        transform = resolve_transform(association, pose_mode, pose_context, frame_index - 1)
        points = generate_pointcloud(
            rgb_file,
            depth_file,
            transform,
            downsample,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            depth_scale=depth_scale,
        )
        all_points += points
        print("Scene %s frame %d/%d, number of points so far: %d" % (
            scene_name,
            frame_index,
            len(selected_associations),
            len(all_points),
        ))

    write_ply(output_file, all_points)
    return output_file


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='''
    Reconstruct Bonn RGB-D benchmark scenes into one merged PLY point cloud per scene.
    Default pose handling reproduces the WildGS-SLAM / official Bonn correction that
    aligned the scene reconstructions correctly.
    ''')
    parser.add_argument('--dataset_root', default=DEFAULT_DATASET_ROOT, help="root directory containing rgbd_bonn_* scenes (default: %(default)s)")
    parser.add_argument('--output_dir', default=DEFAULT_OUTPUT_DIR, help="directory for reconstructed scene PLY files (default: %(default)s)")
    parser.add_argument('--scene', action='append', help='scene name to reconstruct; pass multiple times to select more than one scene')
    parser.add_argument('--nth', type=int, default=10, help='only consider every nth associated frame (default: %(default)s)')
    parser.add_argument('--downsample', type=int, default=4, help='downsample each depth image by this factor (default: %(default)s)')
    parser.add_argument('--depth_scale', type=float, default=DEFAULT_DEPTH_SCALE, help='raw depth value divisor used to convert depth to meters (default: %(default)s)')
    parser.add_argument('--pose_mode', choices=POSE_MODES, default='wildgs_bonn', help='pose handling mode (default: %(default)s)')
    parser.add_argument('--intrinsics_mode', choices=INTRINSICS_MODES, default='official_rgb', help='intrinsics source (default: %(default)s)')
    args = parser.parse_args()

    args.dataset_root = os.path.abspath(args.dataset_root)
    args.output_dir = os.path.abspath(args.output_dir)

    if args.nth <= 0:
        raise Exception("--nth must be positive")
    if args.downsample <= 0:
        raise Exception("--downsample must be positive")
    if args.depth_scale <= 0:
        raise Exception("--depth_scale must be positive")

    if not os.path.isdir(args.dataset_root):
        raise Exception("Dataset root '%s' does not exist" % args.dataset_root)

    if not os.path.isdir(args.output_dir):
        os.makedirs(args.output_dir)

    output_files = []
    for scene_dir in resolve_scene_dirs(args.dataset_root, args.scene):
        output_files.append(reconstruct_scene(
            scene_dir,
            args.output_dir,
            args.nth,
            args.downsample,
            args.depth_scale,
            args.pose_mode,
            args.intrinsics_mode,
        ))

    print("Wrote %d merged scene point clouds to '%s'" % (len(output_files), args.output_dir))
    
'''

  1. [原始 raw pose]

  conda run -n boxfusion python /data1/Dynamic_datasets/Bonn/tool/reconstruct_bonn_scenes.py \
    --dataset_root /data1/Dynamic_datasets/Bonn/dataset \
    --output_dir /data1/Dynamic_datasets/Bonn/ply_raw \
    --scene rgbd_bonn_balloon \
    --nth 10 \
    --downsample 4 \
    --pose_mode raw \
    --intrinsics_mode official_rgb

  2. [WildGS inverse 版本]

  conda run -n boxfusion python /data1/Dynamic_datasets/Bonn/tool/reconstruct_bonn_scenes.py \
    --dataset_root /data1/Dynamic_datasets/Bonn/dataset \
    --output_dir /data1/Dynamic_datasets/Bonn/ply_wildgs_inverse \
    --scene rgbd_bonn_balloon \
    --nth 10 \
    --downsample 4 \
    --pose_mode wildgs_bonn_inverse \
    --intrinsics_mode official_rgb

    
  3. [直接从数据集加载 all_pose.npy]

  conda run -n boxfusion python /data1/Dynamic_datasets/Bonn/tool/reconstruct_bonn_scenes.py \
    --dataset_root /data1/Dynamic_datasets/Bonn/dataset \
    --output_dir /data1/Dynamic_datasets/Bonn/ply_align \
    --pose_mode npy_align \
    --nth 10 \
    --downsample 4 \
    --intrinsics_mode official_rgb

  只需将 --pose_mode 设为 npy_align, 脚本就会自动从每个场景目录下读取
  all_poses_align.npy, 使用校准后的外参进行重建。其他所有参数（--nth、--downsample、--scene 等）照常使用。

  ---
  这套方法的核心逻辑

  当前默认方法 wildgs_bonn 做的是：

  1. 从 associations.txt 读取每帧：
    - RGB
    - depth
    - pose
  2. 对每帧 pose 做 Bonn/WildGS 修正：
    - T_corr = T_ROS.T @ T @ T_ROS @ T_M
  3. 用首帧做归一化：
    - T_rel = inv(T_corr_first) @ T_corr_i
  4. 用 T_rel 直接变换每帧点云并拼接

  ---
  你可以快速检查脚本帮助

  conda run -n boxfusion python /data1/Dynamic_datasets/Bonn/tool/reconstruct_bonn_scenes.py --help

  ---
  如果你愿意，我下一步还可以继续帮你做一个小优化：

  - 加一个 --preset bonn_wildgs 参数，把
  --pose_mode wildgs_bonn --intrinsics_mode official_rgb
  封装成一个更短的默认预设。
  '''
