#!/usr/bin/env python3
"""
3D Bounding Box Annotation Tool for PLY Point Clouds.
Uses Open3D GUI API for reliable mouse drag + click picking.

Usage:
    conda run -n tr3d python3 annotate_bbox.py \
        --data-dir /data1/VGGT_CA1M/ca1m_vggt_align \
        --output-dir /data1/VGGT_CA1M/ca1m_vggt_align/claude
"""

import argparse
import json
import os
import sys
import tempfile
from glob import glob
from pathlib import Path

import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering


# ──────────────────────────────────────────────────────────────────────────────
# Rotation helpers
# ──────────────────────────────────────────────────────────────────────────────


def _axis_rotation_matrix(axis, angle):
    c, s = np.cos(angle), np.sin(angle)
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)
    if axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
    if axis == 2:
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)
    raise ValueError(f"Invalid rotation axis: {axis}")


def _orthonormalize_rotation(rotation):
    u, _, vh = np.linalg.svd(np.asarray(rotation, dtype=np.float64).reshape(3, 3))
    rotation = u @ vh
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vh
    return rotation


def _rpy_to_rotation_matrix(roll, pitch, yaw):
    return (_axis_rotation_matrix(2, yaw)
            @ _axis_rotation_matrix(1, pitch)
            @ _axis_rotation_matrix(0, roll))


def _rotation_matrix_to_rpy(rotation):
    rotation = _orthonormalize_rotation(rotation)
    pitch = np.arctan2(-rotation[2, 0], np.sqrt(rotation[0, 0] ** 2 + rotation[1, 0] ** 2))
    if np.isclose(abs(rotation[2, 0]), 1.0, atol=1e-8):
        roll = 0.0
        yaw = np.arctan2(-rotation[0, 1], rotation[1, 1])
    else:
        roll = np.arctan2(rotation[2, 1], rotation[2, 2])
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    return np.array([roll, pitch, yaw], dtype=np.float64)


# ──────────────────────────────────────────────────────────────────────────────
# BoundingBox — data model
# ──────────────────────────────────────────────────────────────────────────────


class BoundingBox:
    EDGE_INDICES = [
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7],
    ]
    CORNER_ORDER = [
        "bottom_-x_-y", "bottom_+x_-y", "bottom_+x_+y", "bottom_-x_+y",
        "top_-x_-y", "top_+x_-y", "top_+x_+y", "top_-x_+y",
    ]

    def __init__(self, center=None, extent=None, yaw=0.0, rotation=None, label=""):
        self.center = np.array(center, dtype=np.float64) if center is not None else np.zeros(3)
        self.extent = np.array(extent, dtype=np.float64) if extent is not None else np.ones(3)
        self.rotation = (_axis_rotation_matrix(2, float(yaw)) if rotation is None
                         else _orthonormalize_rotation(rotation))
        self.label = label

    @property
    def rpy(self):
        return _rotation_matrix_to_rpy(self.rotation)

    @property
    def roll(self):
        return float(self.rpy[0])

    @property
    def pitch(self):
        return float(self.rpy[1])

    @property
    def yaw(self):
        return float(self.rpy[2])

    def _rotation_matrix(self):
        return self.rotation

    def get_corners(self):
        dx, dy, dz = self.extent / 2.0
        local = np.array([
            [-dx, -dy, -dz], [+dx, -dy, -dz], [+dx, +dy, -dz], [-dx, +dy, -dz],
            [-dx, -dy, +dz], [+dx, -dy, +dz], [+dx, +dy, +dz], [-dx, +dy, +dz],
        ])
        R = self._rotation_matrix()
        return (R @ local.T).T + self.center

    def to_lineset(self, color=(1, 0, 0)):
        corners = self.get_corners()
        ls = o3d.geometry.LineSet()
        ls.points = o3d.utility.Vector3dVector(corners)
        ls.lines = o3d.utility.Vector2iVector(self.EDGE_INDICES)
        ls.colors = o3d.utility.Vector3dVector([color] * len(self.EDGE_INDICES))
        return ls

    def to_dict(self, box_id=0):
        corners = self.get_corners()
        rpy = self.rpy
        rpy_deg = np.degrees(rpy)
        return {
            "box_id": box_id, "label": self.label,
            "center": self.center.tolist(), "extent": self.extent.tolist(),
            "rotation_matrix": self.rotation.tolist(),
            "rotation_rpy_rad": [round(float(v), 6) for v in rpy],
            "rotation_rpy_deg": [round(float(v), 2) for v in rpy_deg],
            "yaw_rad": round(float(rpy[2]), 6), "yaw_deg": round(float(rpy_deg[2]), 2),
            "corners": corners.tolist(), "corner_order": self.CORNER_ORDER,
        }

    @classmethod
    def from_dict(cls, d):
        if "rotation_matrix" in d:
            rotation = np.array(d["rotation_matrix"], dtype=np.float64)
        elif "rotation_rpy_rad" in d:
            roll, pitch, yaw = d["rotation_rpy_rad"]
            rotation = _rpy_to_rotation_matrix(roll, pitch, yaw)
        else:
            rotation = _axis_rotation_matrix(2, d.get("yaw_rad", 0.0))
        return cls(center=d["center"], extent=d["extent"],
                   rotation=rotation, label=d.get("label", ""))


# ──────────────────────────────────────────────────────────────────────────────
# AnnotationApp — GUI-based main controller
# ──────────────────────────────────────────────────────────────────────────────

class AnnotationApp:
    COLOR_SELECTED = [1.0, 0.0, 0.0, 1.0]
    COLOR_UNSELECTED = [0.0, 0.8, 0.0, 1.0]
    SPEED_MAP = {"fine": 0.2, "default": 1.0, "coarse": 5.0}

    def __init__(self, ply_files, output_dir, start_index=0, downsample_voxel=None,
                 annotation_json=None, annotation_source_file=None):
        self.ply_files = sorted(ply_files)
        self.output_dir = output_dir
        self.file_index = start_index
        self.downsample_voxel = downsample_voxel
        self.annotation_json = os.path.abspath(annotation_json) if annotation_json else None
        self.annotation_source_file = annotation_source_file

        self.pcd = None
        self.pcd_points = None  # numpy cache
        self.pcd_diagonal = 1.0
        self.kd_tree = None
        self.boxes = []
        self.selected = -1
        self.select_all_mode = False
        self.speed = "default"
        self._dirty = False
        self._box_counter = 0  # unique geometry name counter
        self.global_rotation_pivot = None
        self._awaiting_pivot_pick = False

        # ── Build GUI ──
        self.app = gui.Application.instance
        self.app.initialize()

        self.window = self.app.create_window("3D BBox Annotator", 1600, 900)

        # 3D scene widget
        self.scene_widget = gui.SceneWidget()
        self.scene_widget.scene = rendering.Open3DScene(self.window.renderer)
        self.scene_widget.scene.set_background([0.1, 0.1, 0.1, 1.0])
        self.scene_widget.set_view_controls(gui.SceneWidget.Controls.ROTATE_CAMERA)

        # Info label at bottom
        self.info_label = gui.Label("")
        self.info_label.text_color = gui.Color(1.0, 1.0, 1.0)

        # Help panel (hidden by default)
        self.help_label = gui.Label(HELP_TEXT)
        self.help_label.text_color = gui.Color(0.9, 0.9, 0.5)
        self._show_help = False

        # Layout
        self.window.set_on_layout(self._on_layout)
        self.window.add_child(self.scene_widget)
        self.window.add_child(self.info_label)
        self.window.add_child(self.help_label)

        # Events
        self.scene_widget.set_on_mouse(self._on_mouse)
        self.window.set_on_key(self._on_key)
        self.window.set_on_close(self._on_close)

        # Materials
        self.pcd_mat = rendering.MaterialRecord()
        self.pcd_mat.shader = "defaultUnlit"
        self.pcd_mat.point_size = 3.0

        self.line_mat_selected = rendering.MaterialRecord()
        self.line_mat_selected.shader = "unlitLine"
        self.line_mat_selected.line_width = 3.0
        self.line_mat_selected.base_color = self.COLOR_SELECTED

        self.line_mat_unselected = rendering.MaterialRecord()
        self.line_mat_unselected.shader = "unlitLine"
        self.line_mat_unselected.line_width = 2.0
        self.line_mat_unselected.base_color = self.COLOR_UNSELECTED

    # ── Layout ───────────────────────────────────────────────────────────

    def _on_layout(self, layout_context):
        r = self.window.content_rect
        info_h = 24
        help_w = 520 if self._show_help else 0

        self.scene_widget.frame = gui.Rect(0, 0, r.width - help_w, r.height - info_h)
        self.info_label.frame = gui.Rect(4, r.height - info_h, r.width, info_h)

        if self._show_help:
            self.help_label.frame = gui.Rect(r.width - help_w, 0, help_w, r.height - info_h)
            self.help_label.visible = True
        else:
            self.help_label.frame = gui.Rect(0, 0, 0, 0)
            self.help_label.visible = False

    # ── File I/O ─────────────────────────────────────────────────────────

    @property
    def current_file(self):
        return self.ply_files[self.file_index]

    @property
    def current_filename(self):
        return os.path.basename(self.current_file)

    @property
    def json_path(self):
        if (self.annotation_json is not None and self.annotation_source_file == self.current_filename):
            return self.annotation_json
        stem = Path(self.current_filename).stem
        return os.path.join(self.output_dir, f"{stem}_annotations.json")

    @property
    def step_size(self):
        return self.pcd_diagonal * 0.01 * self.SPEED_MAP[self.speed]

    def load_point_cloud(self):
        path = self.current_file
        print(f"\nLoading [{self.file_index+1}/{len(self.ply_files)}]: {self.current_filename}")
        self.global_rotation_pivot = None
        self._awaiting_pivot_pick = False
        pcd = o3d.io.read_point_cloud(path)
        n = len(pcd.points)
        print(f"  Points: {n:,}")

        voxel = self.downsample_voxel
        if voxel is None and n > 8_000_000:
            aabb = pcd.get_axis_aligned_bounding_box()
            diag = np.linalg.norm(aabb.get_extent())
            voxel = diag * (n / 3_000_000) ** (1 / 3) * 0.01

        if voxel is not None and voxel > 0:
            pcd = pcd.voxel_down_sample(voxel)
            print(f"  Downsampled to {len(pcd.points):,}")

        self.pcd = pcd
        self.pcd_points = np.asarray(pcd.points)
        aabb = pcd.get_axis_aligned_bounding_box()
        self.pcd_diagonal = np.linalg.norm(aabb.get_extent())
        self.kd_tree = o3d.geometry.KDTreeFlann(pcd)
        print(f"  AABB diagonal: {self.pcd_diagonal:.3f}")

    def load_annotations(self):
        self.boxes.clear()
        self.selected = -1
        self.select_all_mode = False
        path = self.json_path
        if os.path.exists(path):
            with open(path, "r") as f:
                data = json.load(f)
            for bd in data.get("boxes", []):
                self.boxes.append(BoundingBox.from_dict(bd))
            if self.boxes:
                self.selected = 0
            print(f"  Loaded {len(self.boxes)} box(es) from {os.path.basename(path)}")
        self._dirty = False

    def save_annotations(self):
        data = {
            "source_file": self.current_filename,
            "num_boxes": len(self.boxes),
            "boxes": [b.to_dict(i) for i, b in enumerate(self.boxes)],
        }
        save_path = self.json_path
        save_dir = os.path.dirname(save_path) or "."
        os.makedirs(save_dir, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=save_dir, suffix=".json.tmp")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp, save_path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        self._dirty = False
        print(f"  Saved {len(self.boxes)} box(es) -> {os.path.basename(save_path)}")

    # ── Scene geometry management ────────────────────────────────────────

    def _is_box_visually_selected(self, index):
        return self.select_all_mode or index == self.selected

    def _rebuild_scene(self, reset_camera=True):
        """Clear and rebuild all geometry in the 3D scene."""
        self.scene_widget.scene.clear_geometry()
        self._box_counter = 0

        # Add point cloud
        self.scene_widget.scene.add_geometry("pointcloud", self.pcd, self.pcd_mat)

        # Add box linesets
        for i, box in enumerate(self.boxes):
            mat = self.line_mat_selected if self._is_box_visually_selected(i) else self.line_mat_unselected
            name = f"box_{self._box_counter}"
            self._box_counter += 1
            self.scene_widget.scene.add_geometry(name, box.to_lineset(), mat)

        if reset_camera:
            bounds = self.scene_widget.scene.bounding_box
            self.scene_widget.setup_camera(60.0, bounds, bounds.get_center().astype(np.float32))

        self._update_info()

    def _refresh_boxes(self):
        """Remove and re-add only box linesets (keep point cloud, keep camera)."""
        # Remove old boxes
        names_to_remove = []
        for i in range(self._box_counter):
            name = f"box_{i}"
            if self.scene_widget.scene.has_geometry(name):
                names_to_remove.append(name)
        for name in names_to_remove:
            self.scene_widget.scene.remove_geometry(name)

        # Re-add
        self._box_counter = 0
        for i, box in enumerate(self.boxes):
            mat = self.line_mat_selected if self._is_box_visually_selected(i) else self.line_mat_unselected
            name = f"box_{self._box_counter}"
            self._box_counter += 1
            self.scene_widget.scene.add_geometry(name, box.to_lineset(), mat)

        self._update_info()
        self.window.post_redraw()

    def _update_info(self):
        sel = ""
        if 0 <= self.selected < len(self.boxes):
            b = self.boxes[self.selected]
            lbl = f' "{b.label}"' if b.label else ""
            sel = f" | Box {self.selected}{lbl}"
        mode = " | ALL-BOX" if self.select_all_mode and self.boxes else ""
        pivot = ""
        if self._awaiting_pivot_pick:
            pivot = " | Picking pivot..."
        elif self.global_rotation_pivot is not None:
            pivot_vals = np.round(self.global_rotation_pivot, 3)
            pivot = f" | Pivot={pivot_vals.tolist()}"
        text = (f"[{self.file_index+1}/{len(self.ply_files)}] {self.current_filename}  |  "
                f"Speed: {self.speed}  |  {len(self.boxes)} boxes{mode}{sel}{pivot}"
                f"{'  *unsaved*' if self._dirty else ''}")
        self.info_label.text = text

    # ── 3D Picking ───────────────────────────────────────────────────────

    def _pick_point_at_pixel(self, px, py):
        """Ray-cast through pixel (px, py) and find frontmost point in the cloud."""
        scene = self.scene_widget.scene
        cam = scene.camera

        # Get view and projection matrices
        view_mat = np.array(cam.get_view_matrix())       # 4x4
        proj_mat = np.array(cam.get_projection_matrix())  # 4x4

        # Viewport size
        frame = self.scene_widget.frame
        w, h = frame.width, frame.height
        if w <= 0 or h <= 0:
            return None

        # Normalized device coordinates [-1, 1]
        ndc_x = (2.0 * px / w) - 1.0
        ndc_y = 1.0 - (2.0 * py / h)  # flip Y

        # Unproject: clip -> eye -> world
        inv_proj = np.linalg.inv(proj_mat)
        inv_view = np.linalg.inv(view_mat)

        # Near and far points in clip space
        near_clip = np.array([ndc_x, ndc_y, -1.0, 1.0])
        far_clip = np.array([ndc_x, ndc_y, 1.0, 1.0])

        near_eye = inv_proj @ near_clip
        near_eye /= near_eye[3]
        far_eye = inv_proj @ far_clip
        far_eye /= far_eye[3]

        near_world = (inv_view @ near_eye)[:3]
        far_world = (inv_view @ far_eye)[:3]

        ray_origin = near_world
        ray_dir = far_world - near_world
        ray_dir = ray_dir / np.linalg.norm(ray_dir)

        # Find nearest point to ray
        points = self.pcd_points
        v = points - ray_origin
        t_proj = v @ ray_dir

        v_sq = np.sum(v * v, axis=1)
        perp_sq = np.maximum(v_sq - t_proj * t_proj, 0.0)
        t_sq = np.maximum(t_proj * t_proj, 1e-20)
        angular_sq = perp_sq / t_sq
        angular_sq[t_proj <= 0] = np.inf

        cone = 0.001  # ~1.8 deg
        candidates = angular_sq < cone
        if np.any(candidates):
            t_masked = t_proj.copy()
            t_masked[~candidates] = np.inf
            idx = np.argmin(t_masked)
        else:
            idx = np.argmin(angular_sq)
            if angular_sq[idx] > 0.05:
                return None

        return points[idx].copy()

    def _estimate_local_extent(self, center_point, k=2000):
        [count, idx, _] = self.kd_tree.search_knn_vector_3d(center_point, k)
        pts = self.pcd_points[idx]
        extent = pts.max(axis=0) - pts.min(axis=0)
        min_ext = self.pcd_diagonal * 0.03
        return np.maximum(extent, min_ext) * 1.2

    def _set_global_rotation_pivot(self, point):
        self.global_rotation_pivot = np.array(point, dtype=np.float64)
        self._awaiting_pivot_pick = False
        self._update_info()
        print(f"  Global rotation pivot set to {self.global_rotation_pivot.round(3)}")

    def _clear_global_rotation_pivot(self):
        self.global_rotation_pivot = None
        self._awaiting_pivot_pick = False
        self._update_info()
        print("  Cleared global rotation pivot.")

    def _begin_global_rotation_pivot_pick(self):
        self._awaiting_pivot_pick = True
        self._update_info()
        print("  Click a point to set the global rotation pivot.")

    # ── Mouse handler ────────────────────────────────────────────────────

    def _on_mouse(self, event):
        if (self._awaiting_pivot_pick
                and event.type == gui.MouseEvent.Type.BUTTON_DOWN
                and event.is_button_down(gui.MouseButton.LEFT)):
            pt = self._pick_point_at_pixel(event.x, event.y)
            if pt is not None:
                self._set_global_rotation_pivot(pt)
            else:
                self._awaiting_pivot_pick = False
                self._update_info()
                print("  No point picked; global rotation pivot unchanged.")
            return gui.Widget.EventCallbackResult.CONSUMED

        # Ctrl + Left click = create box at clicked point
        if (event.type == gui.MouseEvent.Type.BUTTON_DOWN
                and event.is_button_down(gui.MouseButton.LEFT)
                and event.is_modifier_down(gui.KeyModifier.CTRL)):
            pt = self._pick_point_at_pixel(event.x, event.y)
            if pt is not None:
                extent = self._estimate_local_extent(pt)
                box = BoundingBox(center=pt, extent=extent)
                self.boxes.append(box)
                self.selected = len(self.boxes) - 1
                self._dirty = True
                self._refresh_boxes()
                print(f"  + Box {self.selected} at {pt.round(3)}")
            return gui.Widget.EventCallbackResult.CONSUMED

        # Shift + Left click = move selected box to clicked point
        if (event.type == gui.MouseEvent.Type.BUTTON_DOWN
                and event.is_button_down(gui.MouseButton.LEFT)
                and event.is_modifier_down(gui.KeyModifier.SHIFT)):
            if 0 <= self.selected < len(self.boxes):
                pt = self._pick_point_at_pixel(event.x, event.y)
                if pt is not None:
                    self.boxes[self.selected].center = pt
                    self._dirty = True
                    self._refresh_boxes()
                    print(f"  -> Box {self.selected} moved to {pt.round(3)}")
            return gui.Widget.EventCallbackResult.CONSUMED

        # Everything else (plain drag, scroll, etc.) → default handler
        return gui.Widget.EventCallbackResult.IGNORED

    # ── Keyboard handler ─────────────────────────────────────────────────

    def _on_key(self, event):
        # Window.set_on_key callback must return bool: True=handled, False=pass
        if event.type != gui.KeyEvent.Type.DOWN:
            return False

        key = event.key

        # ── File navigation / pivot ──
        if key == ord('P'):
            self._clear_global_rotation_pivot()
            return True
        if key == ord('n'):
            self._switch_file(self.file_index + 1)
            return True
        if key == ord('p'):
            self._switch_file(self.file_index - 1)
            return True
        if key == ord('g'):
            self._goto_file()
            return True

        # ── Pivot picking ──
        if key == ord('y'):
            self._begin_global_rotation_pivot_pick()
            return True

        # ── Box creation / placement ──
        if key == ord('w'):
            self._add_box_screen_center()
            return True
        if key == ord('v'):
            self._move_box_screen_center()
            return True
        if key == ord('a'):
            self._add_box_centroid()
            return True

        # ── Box selection / delete ──
        if key == gui.KeyName.DELETE:
            self._delete_selected()
            return True
        if key == gui.KeyName.TAB:
            self._select_cycle(+1)
            return True
        if key == ord('b'):
            self._select_cycle(-1)
            return True

        # ── Auto-fit ──
        if key == ord('t'):
            self._autofit()
            return True

        # ── All-box mode ──
        if key == ord('m'):
            self._toggle_select_all_mode()
            return True

        # ── Translation: arrow keys + PgUp/PgDn ──
        if key == gui.KeyName.RIGHT:
            self._translate(0, +1); return True
        if key == gui.KeyName.LEFT:
            self._translate(0, -1); return True
        if key == gui.KeyName.UP:
            self._translate(1, +1); return True
        if key == gui.KeyName.DOWN:
            self._translate(1, -1); return True
        if key == gui.KeyName.PAGE_UP:
            self._translate(2, +1); return True
        if key == gui.KeyName.PAGE_DOWN:
            self._translate(2, -1); return True

        # ── Scaling: number keys ──
        if key == ord('1'):
            self._scale(0, -1); return True
        if key == ord('2'):
            self._scale(0, +1); return True
        if key == ord('3'):
            self._scale(1, -1); return True
        if key == ord('4'):
            self._scale(1, +1); return True
        if key == ord('5'):
            self._scale(2, -1); return True
        if key == ord('6'):
            self._scale(2, +1); return True

        # ── Rotation ──
        if key == ord('Z'):
            self._rotate_selected_frame(2, -1); return True
        if key == ord('X'):
            self._rotate_selected_frame(2, +1); return True
        if key == ord('J'):
            self._rotate_selected_frame(0, -1); return True
        if key == ord('K'):
            self._rotate_selected_frame(0, +1); return True
        if key == ord('U'):
            self._rotate_selected_frame(1, -1); return True
        if key == ord('O'):
            self._rotate_selected_frame(1, +1); return True
        if key == ord('z'):
            self._rotate(-1); return True
        if key == ord('x'):
            self._rotate(+1); return True

        # ── 90° Flip around world X / Y axis ──
        if key == ord('7'):
            self._flip_90(0, +1); return True
        if key == ord('8'):
            self._flip_90(0, -1); return True
        if key == ord('9'):
            self._flip_90(1, +1); return True
        if key == ord('0'):
            self._flip_90(1, -1); return True

        # ── Speed ──
        if key == ord('f'):
            self.speed = "fine"
            print(f"  Speed: fine (0.2x)")
            self._update_info(); return True
        if key == ord('d'):
            self.speed = "default"
            print(f"  Speed: default (1.0x)")
            self._update_info(); return True
        if key == ord('c'):
            self.speed = "coarse"
            print(f"  Speed: coarse (5.0x)")
            self._update_info(); return True

        # ── Label / Save / Help / Info ──
        if key == ord('l'):
            self._set_label(); return True
        if key == ord('s'):
            self.save_annotations()
            self._update_info(); return True
        if key == ord('h'):
            self._show_help = not self._show_help
            self.window.set_needs_layout(); return True
        if key == ord('i'):
            self._print_info(); return True

        return False  # unhandled key → pass to default

    # ── Action implementations ───────────────────────────────────────────

    def _switch_file(self, new_index):
        if new_index < 0 or new_index >= len(self.ply_files):
            print("  Already at boundary.")
            return
        if self._dirty:
            self.save_annotations()
        self.file_index = new_index
        self.load_point_cloud()
        self.load_annotations()
        self._rebuild_scene(reset_camera=True)

    def _goto_file(self):
        try:
            import tkinter as tk
            from tkinter import simpledialog
            root = tk.Tk()
            root.withdraw()
            idx = simpledialog.askinteger(
                "Go To", f"File index (1-{len(self.ply_files)}):",
                minvalue=1, maxvalue=len(self.ply_files))
            root.destroy()
            if idx is not None:
                self._switch_file(idx - 1)
        except Exception as e:
            print(f"  Goto error: {e}")

    def _add_box_screen_center(self):
        """Create box at screen center (W key)."""
        frame = self.scene_widget.frame
        pt = self._pick_point_at_pixel(frame.width / 2.0, frame.height / 2.0)
        if pt is not None:
            extent = self._estimate_local_extent(pt)
            box = BoundingBox(center=pt, extent=extent)
            self.boxes.append(box)
            self.selected = len(self.boxes) - 1
            self._dirty = True
            self._refresh_boxes()
            print(f"  + Box {self.selected} at screen center {pt.round(3)}")
        else:
            print("  No point at screen center.")

    def _move_box_screen_center(self):
        """Move selected box to screen center (V key)."""
        if self.selected < 0 or not self.boxes:
            return
        frame = self.scene_widget.frame
        pt = self._pick_point_at_pixel(frame.width / 2.0, frame.height / 2.0)
        if pt is not None:
            self.boxes[self.selected].center = pt
            self._dirty = True
            self._refresh_boxes()
            print(f"  -> Box {self.selected} moved to {pt.round(3)}")

    def _add_box_centroid(self):
        center = self.pcd_points.mean(axis=0)
        aabb_ext = self.pcd.get_axis_aligned_bounding_box().get_extent()
        extent = np.maximum(aabb_ext * 0.1, 0.01)
        box = BoundingBox(center=center, extent=extent)
        self.boxes.append(box)
        self.selected = len(self.boxes) - 1
        self._dirty = True
        self._refresh_boxes()
        print(f"  + Box {self.selected} at centroid")

    def _delete_selected(self):
        if self.selected < 0 or not self.boxes:
            return
        idx = self.selected
        self.boxes.pop(idx)
        self._dirty = True
        if not self.boxes:
            self.selected = -1
            self.select_all_mode = False
        elif idx >= len(self.boxes):
            self.selected = len(self.boxes) - 1
        self._refresh_boxes()
        print(f"  Deleted box {idx}")

    def _select_cycle(self, direction):
        if not self.boxes:
            self.selected = -1
            return
        self.selected = (self.selected + direction) % len(self.boxes)
        self._refresh_boxes()
        b = self.boxes[self.selected]
        print(f"  Selected Box {self.selected} label=\"{b.label}\" center={b.center.round(3)}")

    def _toggle_select_all_mode(self):
        if not self.boxes:
            print("  No boxes to select.")
            return
        if not (0 <= self.selected < len(self.boxes)):
            self.selected = 0
        self.select_all_mode = not self.select_all_mode
        self._refresh_boxes()
        print(f"  All-box mode: {'ON' if self.select_all_mode else 'OFF'}")

    def _translate(self, axis, direction):
        if not self.boxes:
            return
        delta = direction * self.step_size
        if self.select_all_mode:
            for box in self.boxes:
                box.center[axis] += delta
        else:
            if not (0 <= self.selected < len(self.boxes)):
                return
            self.boxes[self.selected].center[axis] += delta
        self._dirty = True
        self._refresh_boxes()

    def _scale(self, axis, direction):
        if self.selected < 0 or not self.boxes:
            return
        box = self.boxes[self.selected]
        box.extent[axis] += direction * self.step_size
        box.extent[axis] = max(box.extent[axis], 0.001)
        self._dirty = True
        self._refresh_boxes()

    def _apply_world_rotation(self, box, rotation):
        box.rotation = _orthonormalize_rotation(rotation @ box.rotation)

    def _rotate_boxes_about_pivot(self, axis, direction, pivot, boxes):
        angle_step = np.radians(2.0) * self.SPEED_MAP[self.speed]
        delta_angle = direction * angle_step
        rotation = _axis_rotation_matrix(axis, delta_angle)
        pivot = np.asarray(pivot, dtype=np.float64)
        for box in boxes:
            offset = box.center - pivot
            box.center = rotation @ offset + pivot
            self._apply_world_rotation(box, rotation)
        self._dirty = True
        self._refresh_boxes()

    def _rotate(self, direction):
        if not self.boxes:
            return
        if self.select_all_mode:
            pivot = np.mean([box.center for box in self.boxes], axis=0)
            self._rotate_boxes_about_pivot(2, direction, pivot, self.boxes)
        else:
            if not (0 <= self.selected < len(self.boxes)):
                return
            box = self.boxes[self.selected]
            rotation = _axis_rotation_matrix(2, direction * np.radians(2.0) * self.SPEED_MAP[self.speed])
            self._apply_world_rotation(box, rotation)
            self._dirty = True
            self._refresh_boxes()

    def _get_global_rotation_pivot(self, axis):
        if axis in (0, 1) and self.global_rotation_pivot is not None:
            return self.global_rotation_pivot.copy()
        if 0 <= self.selected < len(self.boxes):
            if axis in (0, 1) and self.global_rotation_pivot is None:
                print("  No custom pivot set; using selected box center.")
            return self.boxes[self.selected].center.copy()
        return None

    def _rotate_selected_frame(self, axis, direction):
        if not self.boxes:
            return
        pivot = self._get_global_rotation_pivot(axis)
        if pivot is None:
            print("  Select a reference box first.")
            return
        self._rotate_boxes_about_pivot(axis, direction, pivot, self.boxes)
        axis_name = "XYZ"[axis]
        print(f"  Rotated all boxes around pivot {np.round(pivot, 3)} on world-{axis_name}")

    def _flip_90(self, axis, direction):
        """Flip box(es) by exactly 90 degrees around world X (axis=0) or Y (axis=1).

        direction: +1 for +90 deg, -1 for -90 deg.

        Single-box mode: rotates selected box in-place around its own center.
        All-box mode: rotates all boxes around pivot (custom pivot if set,
                      otherwise mean center of all boxes).
        """
        if not self.boxes:
            return
        angle = direction * np.pi / 2.0
        rotation = _axis_rotation_matrix(axis, angle)
        axis_name = "XY"[axis]
        sign = "+" if direction > 0 else "-"

        if self.select_all_mode:
            if self.global_rotation_pivot is not None:
                pivot = self.global_rotation_pivot.copy()
            else:
                pivot = np.mean([box.center for box in self.boxes], axis=0)
            for box in self.boxes:
                offset = box.center - pivot
                box.center = rotation @ offset + pivot
                self._apply_world_rotation(box, rotation)
            print(f"  Flipped ALL boxes {sign}90° around world-{axis_name} (pivot={np.round(pivot, 3)})")
        else:
            if not (0 <= self.selected < len(self.boxes)):
                return
            box = self.boxes[self.selected]
            self._apply_world_rotation(box, rotation)
            print(f"  Flipped Box {self.selected} {sign}90° around world-{axis_name} (in-place)")

        self._dirty = True
        self._refresh_boxes()

    def _autofit(self):
        if self.selected < 0 or not self.boxes:
            return
        box = self.boxes[self.selected]
        R = box._rotation_matrix()
        pts_local = (self.pcd_points - box.center) @ R
        half = box.extent / 2.0
        inside = np.all(np.abs(pts_local) <= half, axis=1)
        if inside.sum() < 10:
            inside = np.all(np.abs(pts_local) <= half * 2, axis=1)
        if inside.sum() < 10:
            print(f"  Auto-fit: only {inside.sum()} points, need >= 10")
            return
        pts_in = pts_local[inside]
        local_min, local_max = pts_in.min(axis=0), pts_in.max(axis=0)
        local_center = (local_min + local_max) / 2.0
        new_extent = (local_max - local_min) * 1.05
        box.center = local_center @ R.T + box.center
        box.extent = np.maximum(new_extent, 0.001)
        self._dirty = True
        self._refresh_boxes()
        print(f"  Auto-fit: {inside.sum()} pts, extent={box.extent.round(3)}")

    def _set_label(self):
        if self.selected < 0 or not self.boxes:
            return
        try:
            import tkinter as tk
            from tkinter import simpledialog
            root = tk.Tk()
            root.withdraw()
            current = self.boxes[self.selected].label
            label = simpledialog.askstring("Label", f"Box {self.selected}:", initialvalue=current)
            root.destroy()
            if label is not None:
                self.boxes[self.selected].label = label
                self._dirty = True
                self._update_info()
                print(f"  Box {self.selected} label = \"{label}\"")
        except Exception as e:
            print(f"  Label error: {e}")

    def _print_info(self):
        print(f"\n{'─'*55}")
        print(f"  File: [{self.file_index+1}/{len(self.ply_files)}] {self.current_filename}")
        print(f"  Points: {len(self.pcd.points):,}")
        print(f"  AABB diagonal: {self.pcd_diagonal:.3f}")
        print(f"  Step: {self.step_size:.4f} (speed={self.speed})")
        print(f"  All-box mode: {'ON' if self.select_all_mode else 'OFF'}")
        print(f"  Boxes: {len(self.boxes)}, Selected: {self.selected}")
        if self.global_rotation_pivot is not None:
            print(f"  Global pivot: {self.global_rotation_pivot.round(4)}")
        if self._awaiting_pivot_pick:
            print("  Global pivot: waiting for click pick")
        if 0 <= self.selected < len(self.boxes):
            b = self.boxes[self.selected]
            rpy_deg = np.degrees(b.rpy)
            print(f"    Label=\"{b.label}\"  Center={b.center.round(4)}")
            print(f"    Extent={b.extent.round(4)}  Roll/Pitch/Yaw={rpy_deg.round(1)} deg")
        annotated = sum(1 for f in self.ply_files if os.path.exists(
            os.path.join(self.output_dir, Path(os.path.basename(f)).stem + "_annotations.json")))
        print(f"  Progress: {annotated}/{len(self.ply_files)} files")
        print(f"{'─'*55}")

    def _on_close(self):
        if self._dirty:
            self.save_annotations()
            print("  Auto-saved on exit.")
        return True  # allow close

    # ── Run ───────────────────────────────────────────────────────────────

    def run(self):
        annotated = sum(1 for f in self.ply_files if os.path.exists(
            os.path.join(self.output_dir, Path(os.path.basename(f)).stem + "_annotations.json")))
        print(f"\nProgress: {annotated}/{len(self.ply_files)} files annotated")

        self.load_point_cloud()
        self.load_annotations()
        self._rebuild_scene(reset_camera=True)

        print(HELP_TEXT)
        self.app.run()
        print("\nDone.")


# ──────────────────────────────────────────────────────────────────────────────
# Help text
# ──────────────────────────────────────────────────────────────────────────────

HELP_TEXT = """\
=== 3D BBox Annotator ===

MOUSE (scene view):
  Left-drag     Rotate
  Ctrl+drag     Pan
  Scroll        Zoom

BOX PLACEMENT (mouse click):
  Ctrl+Click    Create box at clicked point
  Shift+Click   Move box to clicked point
  W / V         Create/Move box at screen center
  A             Create box at centroid

AUTO-FIT:
  T             Fit box to enclosed points

TRANSLATE (per-axis):
  Arrow L/R     X -/+
  Arrow U/D     Y +/−
  PgUp/PgDn     Z +/−
  M             Toggle all-box mode
                (translation keys move all boxes when active)

SCALE (per-axis):
  1/2           X extent -/+
  3/4           Y extent -/+
  5/6           Z extent -/+

ROTATION:
  Z / X         Yaw -/+  (rotate selected box)
                All-box mode: rotate all boxes rigidly in XY
  Shift+Z/X     Global rotate around selected box on world Z
  Shift+J/K     Global rotate around picked pivot on world X
  Shift+U/O     Global rotate around picked pivot on world Y
                (falls back to selected box center if no pivot is set)

90° FLIP (fix box-vs-pointcloud plane mismatch):
  7/8           Flip +90°/-90° around world X axis
  9/0           Flip +90°/-90° around world Y axis
                Single box: flip in-place around box center
                All-box mode: flip all boxes around pivot

PIVOT:
  Y             Click next point to set global rotation pivot
  Shift+P       Clear global rotation pivot

SPEED:  F(0.2x)  D(1x)  C(5x)

OTHER:
  Tab/B  Cycle box     Delete  Remove box
  L  Label   S  Save   n/p  Next/Prev file
  G  Goto    H  Help   I  Info
  Q/Esc  Quit (auto-save)
"""


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="3D BBox Annotation Tool")

    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--file", type=str, default=None)
    parser.add_argument("--annotation-json", type=str, default=None)
    parser.add_argument("--downsample", type=float, default=None)
    args = parser.parse_args()

    data_dir = '/data1/Dynamic_datasets/Bonn/ply_wildgs_no_people_align_gravity'
    output_dir = '/data1/Dynamic_datasets/Bonn/ply_wildgs_no_people_align_GT_box/'

    ply_files = sorted(glob(os.path.join(data_dir, "*.ply")))
    if not ply_files:
        print(f"Error: No .ply files in {data_dir}")
        sys.exit(1)
    print(f"Found {len(ply_files)} PLY files")

    start = args.start
    annotation_source_file = None
    if args.annotation_json:
        annotation_json = os.path.abspath(args.annotation_json)
        with open(annotation_json, "r") as f:
            annotation_data = json.load(f)
        annotation_source_file = annotation_data.get("source_file")
        if not annotation_source_file:
            print(f"Error: source_file missing in {args.annotation_json}")
            sys.exit(1)
        if not args.file:
            target_name = os.path.basename(annotation_source_file)
            matches = [i for i, f in enumerate(ply_files) if os.path.basename(f) == target_name]
            if not matches:
                print(f"Error: source_file {annotation_source_file} not found in {data_dir}")
                sys.exit(1)
            start = matches[0]

    if args.file:
        target = os.path.abspath(os.path.join(data_dir, args.file)
                                 if not os.path.isabs(args.file) else args.file)
        try:
            start = [os.path.abspath(f) for f in ply_files].index(target)
        except ValueError:
            print(f"Error: {args.file} not found")
            sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)
    app = AnnotationApp(
        ply_files,
        output_dir,
        start,
        args.downsample,
        annotation_json=args.annotation_json,
        annotation_source_file=annotation_source_file,
    )
    app.run()


if __name__ == "__main__":
    main()