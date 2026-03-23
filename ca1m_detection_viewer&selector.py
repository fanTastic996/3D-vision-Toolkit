#!/home/fanwg/anaconda3/envs/tr3d/bin/python3
"""
CA1M 3D Detection 六方法对比筛选工具

同时打开6个3D可视化窗口（2行×3列），每个窗口显示原始mesh叠加一种检测方法的结果。
支持键盘快捷键在场景间切换、标记/取消标记场景。

用法:
    conda run -n tr3d python ca1m_detection_viewer.py
    conda run -n tr3d python ca1m_detection_viewer.py --start-idx 10

键盘操作（在任意窗口中按下即可）:
    D / →       下一个场景
    A / ←       上一个场景
    W / ↑       向前跳10个场景
    S_arrow / ↓ 向后跳10个场景 (注意: S键用于保存)
    Space / F   标记/取消标记当前场景
    X           取消标记当前场景（仅删除）
    C           同步所有窗口的相机视角（以当前焦点窗口为准）
    R           重置当前视角
    S           保存进度
    Q           退出并保存
"""

import open3d as o3d
import json
import sys
import time
from pathlib import Path
from typing import List, Set
import logging
import argparse

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# ==================== 方法配置 ====================
METHODS = [
    ('BoxFusion',  '{scene_id}_ours.ply'),
    ('DynaBox',    '{scene_id}.ply'),
    ('fcaf-try2',  '{scene_id}_fcaf.ply'),
    ('GT',         '{scene_id}_gt.ply'),
    ('OASeg',      '{scene_id}_oaseg.ply'),
    ('spatialLM',  '{scene_id}_slm.ply'),
]

# GLFW key codes
KEY_RIGHT = 262
KEY_LEFT  = 263
KEY_UP    = 265
KEY_DOWN  = 264


class DetectionViewer:
    """CA1M 3D Detection 多方法对比查看器"""

    def __init__(self, dataset_root: str, detection_root: str, output_dir: str):
        self.dataset_root = Path(dataset_root)
        self.detection_root = Path(detection_root)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 查找6种方法共有的场景
        self.scenes: List[str] = self._find_common_scenes()
        if not self.scenes:
            logger.error("未找到6种方法共有的场景！请检查数据路径。")
            sys.exit(1)

        self.current_idx: int = 0
        self.selected: Set[str] = set()
        self.vis_list: list = []
        self.need_reload: bool = False
        self.running: bool = True

        # 加载上次的状态
        self._load_state()

    def _find_common_scenes(self) -> List[str]:
        """查找所有6种方法都包含检测结果的场景"""
        # 获取数据集中有 mesh.ply 的场景
        dataset_scenes = set()
        for d in sorted(self.dataset_root.iterdir()):
            if d.is_dir() and (d / 'mesh.ply').exists():
                dataset_scenes.add(d.name)
        logger.info(f"数据集场景数 (有mesh.ply): {len(dataset_scenes)}")

        # 取6种方法的交集
        common = dataset_scenes.copy()
        for method_name, pattern in METHODS:
            method_dir = self.detection_root / method_name
            if not method_dir.exists():
                logger.error(f"方法目录不存在: {method_dir}")
                return []

            method_scenes = set()
            suffix = pattern.replace('{scene_id}', '').replace('.ply', '')
            for f in method_dir.glob('*.ply'):
                name = f.stem
                if suffix:
                    if name.endswith(suffix):
                        method_scenes.add(name[:-len(suffix)])
                else:
                    method_scenes.add(name)

            before = len(common)
            common &= method_scenes
            logger.info(f"  {method_name}: {len(method_scenes)} 个场景 (交集: {before} -> {len(common)})")

        result = sorted(common)
        logger.info(f"6种方法共有场景: {len(result)}")
        return result

    # ==================== 状态持久化 ====================

    def _state_file(self) -> Path:
        return self.output_dir / 'ca1m_selection_state.json'

    def _load_state(self):
        """加载之前保存的选择状态"""
        sf = self._state_file()
        if sf.exists():
            try:
                with open(sf) as f:
                    data = json.load(f)
                self.selected = set(data.get('selected', []))
                last_scene = data.get('last_scene', '')
                if last_scene in self.scenes:
                    self.current_idx = self.scenes.index(last_scene)
                logger.info(f"已加载状态: {len(self.selected)} 个已选场景, 上次位置: {last_scene}")
            except (json.JSONDecodeError, KeyError) as e:
                logger.warning(f"加载状态失败: {e}")

    def _save_state(self):
        """保存选择状态到文件"""
        data = {
            'selected': sorted(self.selected),
            'total_common_scenes': len(self.scenes),
            'last_scene': self.scenes[self.current_idx] if self.scenes else '',
            'methods': [m[0] for m in METHODS],
        }
        with open(self._state_file(), 'w') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info(f"已保存: {len(self.selected)} 个已选, 当前场景 [{self.current_idx+1}/{len(self.scenes)}]")

    # ==================== 路径辅助 ====================

    def _mesh_path(self, scene_id: str) -> Path:
        return self.dataset_root / scene_id / 'mesh.ply'

    def _det_path(self, scene_id: str, method_idx: int) -> Path:
        method_name, pattern = METHODS[method_idx]
        filename = pattern.format(scene_id=scene_id)
        return self.detection_root / method_name / filename

    # ==================== 终端状态显示 ====================

    def _print_status(self):
        """打印当前状态到终端"""
        sid = self.scenes[self.current_idx]
        mark = "★ 已标记" if sid in self.selected else "  未标记"

        print(f"\n{'='*70}")
        print(f"  场景: {sid}  [{self.current_idx+1}/{len(self.scenes)}]  {mark}")
        print(f"  已标记: {len(self.selected)}/{len(self.scenes)} 个场景")
        print(f"{'─'*70}")
        print(f"  D/→:下一场景  A/←:上一场景  W/↑:跳+10  ↓:跳-10")
        print(f"  Space/F:标记  X:取消标记  C:同步视角  S:保存  Q:退出")
        if self.selected:
            sel_list = sorted(self.selected)
            if len(sel_list) <= 10:
                print(f"  已选: {sel_list}")
            else:
                print(f"  已选: {sel_list[:10]} ... (+{len(sel_list)-10})")
        print(f"{'='*70}")

    # ==================== 场景加载 ====================

    def _load_current_scene(self):
        """加载当前场景的mesh和6种检测结果"""
        sid = self.scenes[self.current_idx]
        logger.info(f"正在加载场景 {sid} ...")

        t0 = time.time()

        # 读取原始mesh（只读一次，6个窗口共享）
        mesh_path = str(self._mesh_path(sid))
        mesh = o3d.io.read_triangle_mesh(mesh_path)
        if not mesh.has_vertex_normals():
            mesh.compute_vertex_normals()
        if not mesh.has_vertex_colors():
            mesh.paint_uniform_color([0.7, 0.7, 0.7])

        t1 = time.time()
        logger.info(f"  mesh加载耗时: {t1-t0:.1f}s")

        # 为每个窗口加载对应的检测结果
        for i in range(6):
            vis = self.vis_list[i]
            vis.clear_geometries()

            # 添加原始mesh
            vis.add_geometry(mesh, reset_bounding_box=True)

            # 加载该方法的检测结果
            det_path = str(self._det_path(sid, i))
            try:
                det = o3d.io.read_triangle_mesh(det_path)
                if det.has_triangles():
                    if not det.has_vertex_normals():
                        det.compute_vertex_normals()
                    vis.add_geometry(det, reset_bounding_box=False)
                else:
                    # 无面片 → 尝试读取为点云
                    pcd = o3d.io.read_point_cloud(det_path)
                    if not pcd.is_empty():
                        vis.add_geometry(pcd, reset_bounding_box=False)
            except Exception as e:
                logger.warning(f"  加载检测结果失败 [{METHODS[i][0]}]: {e}")

            vis.reset_view_point(True)

        t2 = time.time()
        logger.info(f"  总加载耗时: {t2-t0:.1f}s")
        self._print_status()

    # ==================== 键盘回调 ====================

    def _next_scene(self):
        if self.current_idx < len(self.scenes) - 1:
            self.current_idx += 1
            self.need_reload = True
        else:
            logger.info("已到最后一个场景")

    def _prev_scene(self):
        if self.current_idx > 0:
            self.current_idx -= 1
            self.need_reload = True
        else:
            logger.info("已到第一个场景")

    def _jump_forward(self):
        new_idx = min(self.current_idx + 10, len(self.scenes) - 1)
        if new_idx != self.current_idx:
            self.current_idx = new_idx
            self.need_reload = True

    def _jump_backward(self):
        new_idx = max(self.current_idx - 10, 0)
        if new_idx != self.current_idx:
            self.current_idx = new_idx
            self.need_reload = True

    def _toggle_select(self):
        sid = self.scenes[self.current_idx]
        if sid in self.selected:
            self.selected.discard(sid)
            logger.info(f"取消标记: {sid}")
        else:
            self.selected.add(sid)
            logger.info(f"已标记: {sid}")
        self._print_status()
        self._save_state()

    def _remove_select(self):
        sid = self.scenes[self.current_idx]
        if sid in self.selected:
            self.selected.discard(sid)
            logger.info(f"取消标记: {sid}")
            self._print_status()
            self._save_state()
        else:
            logger.info(f"场景 {sid} 未被标记，无需取消")

    def _sync_cameras(self):
        """同步所有窗口的相机视角（以第一个窗口为准）"""
        if len(self.vis_list) < 2:
            return
        try:
            src_ctrl = self.vis_list[0].get_view_control()
            params = src_ctrl.convert_to_pinhole_camera_parameters()
            for vis in self.vis_list[1:]:
                ctrl = vis.get_view_control()
                ctrl.convert_from_pinhole_camera_parameters(params)
            logger.info("相机视角已同步")
        except Exception as e:
            logger.warning(f"同步视角失败: {e}")

    def _do_save(self):
        self._save_state()
        self._print_status()

    def _do_quit(self):
        self._save_state()
        self.running = False

    # ==================== 主循环 ====================

    def run(self):
        """启动6窗口可视化主循环"""
        W, H = 640, 480
        GAP_X, GAP_Y = 5, 35  # 窗口间距（Y包含标题栏高度）

        # 回调工厂（避免闭包问题）
        def make_cb(action):
            def cb(vis):
                action()
                return False
            return cb

        # 创建6个窗口（2行×3列）
        for i, (method_name, _) in enumerate(METHODS):
            vis = o3d.visualization.VisualizerWithKeyCallback()
            col, row = i % 3, i // 3
            x = 0 + col * (W + GAP_X)
            y = 0 + row * (H + GAP_Y)

            vis.create_window(
                window_name=method_name,
                width=W, height=H,
                left=x, top=y
            )

            # 注册键盘快捷键
            vis.register_key_callback(ord('D'), make_cb(self._next_scene))
            vis.register_key_callback(KEY_RIGHT, make_cb(self._next_scene))
            vis.register_key_callback(ord('A'), make_cb(self._prev_scene))
            vis.register_key_callback(KEY_LEFT, make_cb(self._prev_scene))
            vis.register_key_callback(ord('W'), make_cb(self._jump_forward))
            vis.register_key_callback(KEY_UP, make_cb(self._jump_forward))
            vis.register_key_callback(KEY_DOWN, make_cb(self._jump_backward))
            vis.register_key_callback(ord('F'), make_cb(self._toggle_select))
            vis.register_key_callback(32, make_cb(self._toggle_select))  # Space
            vis.register_key_callback(ord('X'), make_cb(self._remove_select))
            vis.register_key_callback(ord('C'), make_cb(self._sync_cameras))
            vis.register_key_callback(ord('S'), make_cb(self._do_save))
            vis.register_key_callback(ord('Q'), make_cb(self._do_quit))

            # 渲染选项
            opt = vis.get_render_option()
            opt.background_color = [0.1, 0.1, 0.1]  # 深色背景
            opt.point_size = 3.0

            self.vis_list.append(vis)

        # 打印启动信息
        print("\n" + "=" * 70)
        print("  CA1M 3D Detection 六方法对比筛选工具")
        print("=" * 70)
        print(f"  方法: {', '.join(m[0] for m in METHODS)}")
        print(f"  场景总数: {len(self.scenes)} (6种方法共有)")
        print(f"  已标记: {len(self.selected)} 个")
        print(f"  起始位置: [{self.current_idx+1}/{len(self.scenes)}]")
        print("─" * 70)
        print("  键盘操作 (在任意窗���中按下):")
        print("    D / →       下一个场景")
        print("    A / ←       上一个场景")
        print("    W / ↑       向前跳10个场景")
        print("    ↓           向后跳10个场景")
        print("    Space / F   标记/取消标记当前场景")
        print("    X           仅取消标记")
        print("    C           同步所有窗口的相机视角")
        print("    S           保存进度")
        print("    Q           退出并保存")
        print("=" * 70)

        # 加载第一个场景
        self._load_current_scene()

        # 主事件循环
        while self.running:
            if self.need_reload:
                self.need_reload = False
                self._load_current_scene()

            try:
                for vis in self.vis_list:
                    vis.poll_events()
                    vis.update_renderer()
            except Exception:
                logger.info("窗口已关闭")
                self.running = False
                break

            time.sleep(0.01)  # 避免100% CPU

        # 清理
        for vis in self.vis_list:
            try:
                vis.destroy_window()
            except Exception:
                pass

        self._save_state()
        logger.info("程序已退出，选择结果已保存到: " + str(self._state_file()))


def main():
    parser = argparse.ArgumentParser(
        description='CA1M 3D Detection 六方法对比筛选工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
键盘操作 (在任意窗口中按下):
  D / →       下一个场景
  A / ←       上一个场景
  W / ↑       向前跳10个场景
  ↓           向后跳10个场景
  Space / F   标记/取消标记当前场景
  X           仅取消标记
  C           同步所有窗口的相机视角
  S           保存进度
  Q           退出并保存
        """
    )
    parser.add_argument('--dataset-root', default='/data/workdir/CA-1M-slam',
                        help='CA1M数据集根目录 (默认: /data/workdir/CA-1M-slam)')
    parser.add_argument('--detection-root', default='/data1/Dynamic_datasets/plot/CA1M',
                        help='检测结果根目录 (默认: /data1/Dynamic_datasets/plot/CA1M)')
    parser.add_argument('--output-dir', default='/data1/Dynamic_datasets/plot/ca1m_detection_selected',
                        help='输出目录 (默认: /data1/Dynamic_datasets/plot/ca1m_detection_selected)')
    parser.add_argument('--start-idx', type=int, default=None,
                        help='从指定索引开始（覆盖保存的位置，0-based）')
    parser.add_argument('--window-size', type=int, nargs=2, default=[640, 480],
                        metavar=('W', 'H'), help='每个窗口的大小 (默认: 640 480)')

    args = parser.parse_args()

    viewer = DetectionViewer(args.dataset_root, args.detection_root, args.output_dir)

    if args.start_idx is not None:
        if 0 <= args.start_idx < len(viewer.scenes):
            viewer.current_idx = args.start_idx
        else:
            logger.warning(f"起始索引 {args.start_idx} 超出范围 [0, {len(viewer.scenes)-1}]")

    viewer.run()


if __name__ == '__main__':
    main()
