"""
将 PLY 文件（含点云+mesh）绕原点旋转，使当前 Z+ 轴对准指定的目标轴方向。
旋转仅改变坐标，不改变 mesh 拓扑、顶点颜色等属性。

"""

import os
import glob
import numpy as np
import trimesh

# 输入目录（包含子文件夹，递归查找所有 .ply）
INPUT_DIR  = "/home/fanwg/code/OnlineAnySeg/data/Bonn/seg_mesh_align"

# 输出目录（保持与输入相同的子目录结构）
OUTPUT_DIR = "/home/fanwg/code/OnlineAnySeg/data/Bonn/seg_mesh_align_gravity"

# 目标轴方向：将当前 Z+ 旋转对准此方向
# 可选值: "x+", "x-", "y+", "y-", "z+", "z-"
TARGET_AXIS = "x+"


def get_rotation_matrix(target: str) -> np.ndarray:
    """
    计算将 Z+ 轴旋转到 target 方向的 3x3 旋转矩阵。

    原理：构造一个旋转矩阵 R，使得 R @ [0,0,1]^T = target_vector。
    使用 trimesh 的对齐工具，从 Z+ 对齐到目标方向。
    """
    target = target.strip().lower()
    axis_map = {
        "x+": np.array([ 1.0,  0.0,  0.0]),
        "x-": np.array([-1.0,  0.0,  0.0]),
        "y+": np.array([ 0.0,  1.0,  0.0]),
        "y-": np.array([ 0.0, -1.0,  0.0]),
        "z+": np.array([ 0.0,  0.0,  1.0]),
        "z-": np.array([ 0.0,  0.0, -1.0]),
    }
    if target not in axis_map:
        raise ValueError(
            f"TARGET_AXIS='{target}' 无效，可选值: {list(axis_map.keys())}"
        )

    src = np.array([0.0, 0.0, 1.0])  # 当�� Z+
    dst = axis_map[target]

    # 如果方向相同，返回单位矩阵
    if np.allclose(src, dst):
        return np.eye(3)

    # 如果方向相反（180° 旋转），选一个正交轴作旋转轴
    if np.allclose(src, -dst):
        # 绕 X 轴旋转 180°
        return np.array([
            [ 1.0,  0.0,  0.0],
            [ 0.0, -1.0,  0.0],
            [ 0.0,  0.0, -1.0],
        ])

    # 一般情况：Rodrigues 旋转公式
    v = np.cross(src, dst)
    s = np.linalg.norm(v)       # sin(angle)
    c = np.dot(src, dst)        # cos(angle)
    vx = np.array([
        [ 0,   -v[2],  v[1]],
        [ v[2], 0,    -v[0]],
        [-v[1], v[0],  0   ],
    ])
    R = np.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))
    return R


def process_ply(input_path: str, output_path: str, R: np.ndarray):

    mesh = trimesh.load(input_path, process=False)

    # 构造 4x4 齐次变换矩阵（仅旋转，无平移）
    transform = np.eye(4)
    transform[:3, :3] = R

    # apply_transform 会同时旋转顶点和法线，不影响颜色和面片连接关系
    mesh.apply_transform(transform)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    mesh.export(output_path, file_type="ply")


def main():
    R = get_rotation_matrix(TARGET_AXIS)
    print(f"旋转目标: Z+ → {TARGET_AXIS}")
    print(f"旋转矩阵:\n{R}\n")

    ply_files = sorted(glob.glob(os.path.join(INPUT_DIR, "**", "*.ply"), recursive=True))
    if not ply_files:
        print(f"未在 {INPUT_DIR} 下找到任何 .ply 文件")
        return

    print(f"共找到 {len(ply_files)} 个 PLY 文件\n")

    for i, fpath in enumerate(ply_files, 1):
        rel_path = os.path.relpath(fpath, INPUT_DIR)
        out_path = os.path.join(OUTPUT_DIR, rel_path)
        print(f"[{i}/{len(ply_files)}] {rel_path}")
        process_ply(fpath, out_path, R)

    print(f"\n完成！结果保存在: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
