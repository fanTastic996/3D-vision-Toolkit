"""
@Acknowledgment: 
A significant portion of the code in this file is originally authored by Zhirui Gao. 
Huge thanks to the author for their open-source contribution.
Original Author's GitHub: https://github.com/zhirui-gao
"""
import open3d as o3d
import numpy as np
import os
from sklearn.decomposition import PCA
import pdb
import tqdm
from multiprocessing import Pool
from functools import partial
import time

def get_gravity_correction_matrix(gravity_direction):
    """
    根据当前重力指向的轴方向，返回将重力矫正到 -Z 方向的旋转矩阵。

    参数:
        gravity_direction (str): 当前重力指向的方向，可选值:
            "-z" : 重力已指向 -Z（无需矫正）
            "+z" : 重力指向 +Z
            "+x" : 重力指向 +X
            "-x" : 重力指向 -X
            "+y" : 重力指向 +Y
            "-y" : 重力指向 -Y

    返回:
        np.ndarray: 3x3 旋转矩阵
    """
    gravity_rotations = {
        "-z": np.eye(3),                                         # 无需矫正
        "+z": np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]]),     # 绕X轴旋转180°
        "+x": np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]),      # 绕Y轴旋转90°
        "-x": np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]]),      # 绕Y轴旋转-90°
        "+y": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]]),      # 绕X轴旋转-90°
        "-y": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]),      # 绕X轴旋转90°
    }
    if gravity_direction not in gravity_rotations:
        raise ValueError(f"不支持的 gravity_direction: '{gravity_direction}'，"
                         f"可选值: {list(gravity_rotations.keys())}")
    return gravity_rotations[gravity_direction]


def align_scene_to_z_up(pcd, mesh=None, save_pcd_path=None, save_transform_path=None, visualize=False, fit_ground=True, gravity_direction=None):
    """
    将点云/mesh扫描转换为Z轴向上对齐，并尝试将墙壁对齐到X-Y平面

    参数:
        pcd: Open3D PointCloud，用于平面检测计算
        mesh: Open3D TriangleMesh（可选），如果提供则对mesh进行变换并保留三角面片
        visualize (bool): 是否可视化结果
        gravity_direction (str or None): 对齐后重力实际指向的方向，用于矫正重力到 -Z。
            可选值: "+x", "-x", "+y", "-y", "+z", "-z", None(不矫正)

    返回:
        aligned_geometry: 对齐后的mesh（如有）或点云
        transform_matrix (np.ndarray): 应用的4x4变换矩阵
    """
    points = np.asarray(pcd.points)
    centroid = np.mean(points, axis=0)
    distance_threshold = 0.02  # 动态距离阈值
    R_ground = np.eye(3)  # Initialize ground rotation matrix
    if fit_ground:
        plane_model, ground_inliers = pcd.segment_plane(
            distance_threshold=distance_threshold,
            ransac_n=3,
            num_iterations=1000
        )
        [a, b, c, d] = plane_model
        ground_normal = np.array([a, b, c])
        print('ground_normal:', ground_normal)
        # 可视化地面点云
        ground_cloud = pcd.select_by_index(ground_inliers)
        ground_cloud.paint_uniform_color([1, 0, 0])  # 红色表示地面
        if visualize:
            o3d.visualization.draw_geometries([ground_cloud])
        
        # 3. 计算旋转矩阵使地面法向量对齐到Z轴
        z_axis = np.array([0, 0, 1])
        ground_normal = ground_normal / np.linalg.norm(ground_normal)
        
        # 计算旋转轴和角度
        rotation_axis = np.cross(ground_normal, z_axis)
        if np.linalg.norm(rotation_axis) < 1e-6:
            rotation_axis = np.array([0, 1, 0])  # 避免零向量
        else:
            rotation_axis = rotation_axis / np.linalg.norm(rotation_axis)
        
        cos_theta = np.dot(ground_normal, z_axis)
        angle = np.arccos(np.clip(cos_theta, -1.0, 1.0))

        # 使用罗德里格斯公式计算旋转矩阵
        K = np.array([
            [0, -rotation_axis[2], rotation_axis[1]],
            [rotation_axis[2], 0, -rotation_axis[0]],
            [-rotation_axis[1], rotation_axis[0], 0]
        ])
        R_ground = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
        
        # [Alternate] concise method
        # from scipy.spatial.transform import Rotation as R
        # R_ground = R.from_rotvec(rotation_axis * angle).as_matrix()

        # 4. 应用地面旋转
        centered_points = points - centroid
        ground_rotated = (R_ground @ centered_points.T).T
        
        # 5. 检测墙壁平面（垂直平面）
        all_indices = np.arange(len(points))
        non_ground_indices = np.setdiff1d(all_indices, ground_inliers)
        non_ground_points = ground_rotated[non_ground_indices]
        
        # 创建临时点云用于墙壁检测
        temp_pcd = o3d.geometry.PointCloud()
        temp_pcd.points = o3d.utility.Vector3dVector(non_ground_points)
        remaining_pcd = temp_pcd
    else:
        # already z up
        remaining_pcd = pcd
    
    wall_planes = []
    wall_directions = []
    max_points = 0
    best_direction = None
    R_walls = np.eye(3)
    # 检测多个墙壁平面
    for _ in range(6):
        if len(remaining_pcd.points) < 100:
            break
            
        plane_model, inliers = remaining_pcd.segment_plane(
            distance_threshold=distance_threshold,
            ransac_n=3,
            num_iterations=1000
        )
        
        wall_cloud = remaining_pcd.select_by_index(inliers)
        wall_cloud.paint_uniform_color([1, 0, 0])  # 红色表示地面
        if visualize:
            o3d.visualization.draw_geometries([wall_cloud])

        [a, b, c, d] = plane_model
        normal = np.array([a, b, c])
        
        # 检查是否为垂直平面（法向量的Z分量接近0）
        if abs(normal[2]) < 0.1 and np.linalg.norm(normal[:2]) > 0.5:
            # 提取水平方向
            horizontal_dir = normal[:2] / np.linalg.norm(normal[:2])
            wall_directions = horizontal_dir
            print('wall direction',normal)
            if max_points < len(inliers):
                max_points = len(inliers)
                print(max_points)
                best_direction = wall_directions
                 # 计算最佳方向的旋转角度
                angle = np.arctan2(best_direction[1], best_direction[0])
                
                # 创建最终的旋转矩阵
                R_walls = np.array([
                    [np.cos(-angle), -np.sin(-angle), 0],
                    [np.sin(-angle), np.cos(-angle), 0],
                    [0, 0, 1]
                ])
        
        remaining_pcd = remaining_pcd.select_by_index(inliers, invert=True)

    
    # 8. 创建变换矩阵（旋转 + 平移）
    if fit_ground:
        # Compose the transformations: first ground rotation, then wall rotation
        combined_rotation = R_walls @ R_ground
        transform_matrix = np.eye(4)
        transform_matrix[:3, :3] = combined_rotation
        transform_matrix[:3, 3] = -combined_rotation @ centroid
    else:
        # Only wall rotation
        transform_matrix = np.eye(4)
        transform_matrix[:3, :3] = R_walls
        transform_matrix[:3, 3] = -R_walls @ centroid  # 平移使中心到原点
    
    # 8.5 重力方向矫正：如果指定了 gravity_direction，则在已有变换基础上再施加一次旋转
    if gravity_direction is not None:
        R_gravity = get_gravity_correction_matrix(gravity_direction)
        print(f"[Gravity Correction] 当前重力指向 {gravity_direction}，矫正到 -Z")
        gravity_transform = np.eye(4)
        gravity_transform[:3, :3] = R_gravity
        # 将重力矫正旋转左乘到已有变换上
        transform_matrix = gravity_transform @ transform_matrix

    # 9. 应用变换
    if mesh is not None and len(mesh.triangles) > 0:
        # 对mesh进行变换，保留三角面片、顶点颜色、法线等所有属性
        aligned_geometry = o3d.geometry.TriangleMesh(mesh)  # 深拷贝
        aligned_geometry.transform(transform_matrix)
    else:
        # 仅有点云，对点云进行变换，保留颜色、法线等属性
        aligned_geometry = o3d.geometry.PointCloud(pcd)  # 深拷贝
        aligned_geometry.transform(transform_matrix)

    # 10. 保存结果
    if save_pcd_path:
        if isinstance(aligned_geometry, o3d.geometry.TriangleMesh):
            o3d.io.write_triangle_mesh(save_pcd_path, aligned_geometry, print_progress=True)
        else:
            o3d.io.write_point_cloud(save_pcd_path, aligned_geometry, print_progress=True)

    if save_transform_path:
        np.savetxt(save_transform_path, transform_matrix, fmt='%.8f')

    return aligned_geometry, transform_matrix

def visualize_alignment(pcd_orig, pcd_aligned):
    """可视化原始点云和对齐后的点云"""
    pcd_orig.paint_uniform_color([1, 0, 0])  # 红色为原始点云
    pcd_aligned.paint_uniform_color([0, 1, 0])  # 绿色为对齐后点云
    
    # 创建坐标系
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0)
    
    o3d.visualization.draw_geometries([pcd_orig, pcd_aligned, coord_frame])


ply_dir = '/home/fanwg/code/OnlineAnySeg/data/Bonn/seg_mesh_align'
# ply_dir = '/data/datasets/vggt_mesh'
out_dir = '/home/fanwg/code/OnlineAnySeg/data/Bonn/seg_mesh_align_gravity'
transform_output_dir = '/home/fanwg/code/OnlineAnySeg/data/Bonn/seg_mesh_align_gravity_transform/'
# ply_dir = '/data/datasets/ScanNet/'

# ============ 重力方向矫正 ============
# 对齐后如果重力方向不是 -Z，在此处手动指定当前重力实际指向的轴方向，
# 程序会自动旋转使重力最终指向 -Z（即Z轴向上）。
# 可选值: "+x", "-x", "+y", "-y", "+z", "-z", None(不矫正)
# 例如：对齐后发现重力指向了 +X 方向，则设为 "+x"
GRAVITY_DIRECTION = "+z"  # <-- 在此修改，如 "None", "+x", "-y", "+z" 等
# ================================================

scene_names = os.listdir(ply_dir)
os.makedirs(out_dir, exist_ok=True)
os.makedirs(transform_output_dir, exist_ok=True)

idx = 0
for scene_name in scene_names:

    # ply_path = os.path.join(ply_dir, scene_name, 'seg_mesh.ply') # OASeg
    scene_name = scene_name.split('.')[0]
    ply_path = os.path.join(ply_dir, f'{scene_name}.ply')

    # 读取为mesh以保留三角面片、顶点颜色、法线等
    mesh = o3d.io.read_triangle_mesh(ply_path)
    mesh.compute_vertex_normals()  # 确保有法线

    # 同时读取为点云用于平面检测（segment_plane仅支持PointCloud）
    pcd = o3d.io.read_point_cloud(ply_path)

    has_mesh = len(mesh.triangles) > 0
    print(f"\n[{scene_name}] vertices={len(mesh.vertices)}, triangles={len(mesh.triangles)}, has_mesh={has_mesh}")

    # 执行对齐：传入mesh以保留完整几何数据
    transformed_geo, transform = align_scene_to_z_up(
        pcd, mesh=mesh if has_mesh else None,
        save_transform_path=os.path.join(transform_output_dir, f"{scene_name}_gravity_transform.txt"),
        visualize=False, fit_ground=True,
        gravity_direction=GRAVITY_DIRECTION
    )

    # 获取对齐后的顶点用于统计
    if isinstance(transformed_geo, o3d.geometry.TriangleMesh):
        aligned_points = np.asarray(transformed_geo.vertices)
    else:
        aligned_points = np.asarray(transformed_geo.points)

    # scale point cloud
    min_z = np.min(aligned_points[:, 2])
    max_z = np.max(aligned_points[:, 2])
    height = max_z - min_z
    print(f"Original height: {height}")
    estimated_height = 2.5
    scale = estimated_height / height

    # 保存变换后的结果
    out_path = os.path.join(out_dir, f"{scene_name}_align_gravity.ply")
    if isinstance(transformed_geo, o3d.geometry.TriangleMesh):
        o3d.io.write_triangle_mesh(out_path, transformed_geo, print_progress=True)
    else:
        o3d.io.write_point_cloud(out_path, transformed_geo, print_progress=True)

    idx += 1
    print(f"[Aligned] {idx} scenes")

print(f"[{idx}] scenes in total")
