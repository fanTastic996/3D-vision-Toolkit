import argparse
import pickle
import random
from pathlib import Path

import numpy as np
import open3d as o3d


def boxes3d_to_ply(corners, output_path):
    """
    将3D立方体角点转换为带随机颜色的PLY文件

    参数:
        corners: 形状为[N,8,3]的numpy数组，表示N个立方体的8个角点坐标
        output_path: 输出PLY文件路径
    """
    vertices = np.zeros((len(corners) * 8, 3), dtype=np.float32)
    vertex_colors = np.zeros((len(corners) * 8, 3), dtype=np.float32)

    face_template = np.array([
        [0, 1, 2], [0, 2, 3],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6],
        [3, 0, 4], [3, 4, 7],
    ], dtype=np.int32)

    faces = np.zeros((len(corners) * 12, 3), dtype=np.int32)

    for i in range(len(corners)):
        start_idx = i * 8
        end_idx = (i + 1) * 8
        vertices[start_idx:end_idx] = corners[i]
        color = [random.random(), random.random(), random.random()]
        vertex_colors[start_idx:end_idx] = color
        faces[i * 12:(i + 1) * 12] = face_template + start_idx

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(faces)
    mesh.vertex_colors = o3d.utility.Vector3dVector(vertex_colors)

    o3d.io.write_triangle_mesh(str(output_path), mesh)
    print(f"成功保存 {len(corners)} 个带颜色的立方体到: {output_path}")


def load_data(filename):
    """从pickle文件加载数据。"""
    with open(filename, 'rb') as file:
        data = pickle.load(file)
    print(f"已从 {filename} 成功加载数据")
    return data


def extract_pred_boxes(batch_pred_map_cls):
    """从 batch_pred_map_cls 中提取 [N,8,3] 角点数组。"""
    if not isinstance(batch_pred_map_cls, (list, tuple)) or len(batch_pred_map_cls) == 0:
        raise ValueError('pkl 数据为空，或不是预期的 batch_pred_map_cls 结构')

    first_batch = batch_pred_map_cls[0]
    if not isinstance(first_batch, (list, tuple)) or len(first_batch) == 0:
        raise ValueError('batch_pred_map_cls[0] 为空，无法提取 box')

    pred_box = [item[1] for item in first_batch]
    corners = np.stack(pred_box, axis=0)
    if corners.ndim != 3 or corners.shape[1:] != (8, 3):
        raise ValueError(f'提取后的 box 形状异常: {corners.shape}，期望 [N,8,3]')
    return corners.astype(np.float32)


def parse_args():
    parser = argparse.ArgumentParser(description='从 pkl 文件提取 3D box 并导出 ply')
    parser.add_argument('--pkl_path', required=True, help='输入 pkl 文件路径')
    parser.add_argument('--out_dir', required=True, help='输出目录')
    parser.add_argument('--out_name', default='pred.ply', help='输出 ply 文件名')
    return parser.parse_args()


def main():
    args = parse_args()
    pkl_path = Path(args.pkl_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    batch_pred_map_cls = load_data(pkl_path)
    pred_box = extract_pred_boxes(batch_pred_map_cls)
    output_path = out_dir / args.out_name
    boxes3d_to_ply(pred_box, output_path)


if __name__ == '__main__':
    main()


'''
python vis_box_pkl.py \
    --pkl_path /home/lyq/myprojects/4DBox/DynaBox/results/tum/rgbd_dataset_freiburg3_walking_xyz_boxes.pkl \
    --out_dir /home/lyq/myprojects/4DBox/DynaBox/results/tum_ply/rgbd_dataset_freiburg3_walking_xyz_boxes.ply
'''