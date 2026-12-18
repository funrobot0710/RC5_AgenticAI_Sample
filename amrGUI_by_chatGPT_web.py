#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AMR A-to-B GUI (PyQt5)

依據使用手冊 v1.8.7 的 API：
- /get_map_info
- /get_map
- /get_misc
- /set_job   (cmd=100 Move to target)
- /get_plan_path

功能：
1. 讀取 SLAM / application map
2. 在地圖上點選 A / B 點
3. 顯示目前機器位置與規劃路徑
4. 送出 Move to target 任務

注意：
- 手冊中的 Move to target(cmd=100) 只需要送目標點 target[0]；
  真正的起點仍以機器目前定位位置為準。
- GUI 仍提供 A 點標記，方便操作員在畫面上指定「預期起點 / 終點」。
- 若要讓規劃考慮虛擬牆 / 區域圖 / 路徑規劃圖，請在 map layers 輸入對應索引。
"""

import json
import math
import struct
import sys
import zlib
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import requests
from PyQt5.QtCore import QPoint, QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)


@dataclass
class MapInfo:
    width: int
    height: int
    orgx: float
    orgy: float
    scale: float


@dataclass
class Pose:
    x: float
    y: float
    a: float = 0.0


class AMRClient:
    def __init__(self, ip: str, port: int, mac: str, timeout: float = 8.0):
        self.ip = ip.strip()
        self.port = int(port)
        self.mac = mac.strip()
        self.timeout = timeout

    @property
    def base_url(self) -> str:
        return f"http://{self.ip}:{self.port}"

    def _post_json(self, path: str, payload: dict):
        url = f"{self.base_url}{path}"
        r = requests.post(url, json=payload, timeout=self.timeout)
        r.raise_for_status()
        return r

    def get_map_info(self) -> MapInfo:
        r = self._post_json("/get_map_info", {"mac": self.mac})
        data = r.json()["map_info"]
        return MapInfo(
            width=int(data["width"]),
            height=int(data["height"]),
            orgx=float(data["orgx"]),
            orgy=float(data["orgy"]),
            scale=float(data["scale"]),
        )

    def get_map(self, index: int, map_info: MapInfo, x: int = 0, y: int = 0,
                width: Optional[int] = None, height: Optional[int] = None) -> np.ndarray:
        width = map_info.width if width is None else int(width)
        height = map_info.height if height is None else int(height)
        payload = {
            "get_map": {
                "index": int(index),
                "x": int(x),
                "y": int(y),
                "width": width,
                "height": height,
            },
            "mac": self.mac,
        }
        r = self._post_json("/get_map", payload)
        raw = r.content
        if len(raw) in (0, 5):
            raise RuntimeError("get_map 失敗，請確認 index / 範圍是否正確")
        decompressed = zlib.decompress(raw)
        arr = np.frombuffer(decompressed, dtype=np.int8)
        expected = width * height
        if arr.size != expected:
            raise RuntimeError(f"地圖資料長度異常：預期 {expected}，實際 {arr.size}")
        return arr.reshape((height, width))

    def get_misc(self) -> dict:
        r = self._post_json("/get_misc", {"mac": self.mac})
        return r.json()

    def get_robot_pose(self) -> Pose:
        misc = self.get_misc()
        pos = misc["position"]
        return Pose(float(pos["x"]), float(pos["y"]), float(pos.get("a", 0.0)))

    def get_status_summary(self) -> str:
        misc = self.get_misc()
        pos = misc.get("position", {})
        status = misc.get("status", {})
        battery = misc.get("battery", {})
        return (
            f"name={status.get('name', '')}, status={status.get('status', '')}, "
            f"info={status.get('info', '')}, x={pos.get('x', '')}, y={pos.get('y', '')}, "
            f"a={pos.get('a', '')}, battery={battery.get('power', '')}%"
        )

    def set_job_move_to_target(
        self,
        target: Pose,
        map_layers: Sequence[int],
        job_name: str,
        data_text: str = "",
    ) -> str:
        payload = {
            "set_job": {
                "cmd": 100,
                "power": 3,
                "map": list(map_layers),
                "target": [{"x": float(target.x), "y": float(target.y), "a": float(target.a)}],
                "name": job_name,
                "data": data_text,
            },
            "mac": self.mac,
        }
        r = self._post_json("/set_job", payload)
        txt = r.text.strip().strip('"')
        return txt or "(empty)"

    def stop_job(self) -> str:
        payload = {
            "set_job": {
                "cmd": 19,
                "power": 3,
                "map": [],
                "target": [],
                "name": "stop_from_gui",
                "data": "",
            },
            "mac": self.mac,
        }
        r = self._post_json("/set_job", payload)
        txt = r.text.strip().strip('"')
        return txt or "(empty)"

    def get_plan_path(self) -> List[Pose]:
        r = self._post_json("/get_plan_path", {"mac": self.mac})
        raw = r.content
        if len(raw) == 0:
            raise RuntimeError("get_plan_path 失敗或目前尚未產生路徑")
        decompressed = zlib.decompress(raw)
        if len(decompressed) % 12 != 0:
            raise RuntimeError("路徑資料長度不是 12 bytes 的倍數")
        values = struct.unpack("<" + "f" * (len(decompressed) // 4), decompressed)
        poses = []
        for i in range(0, len(values), 3):
            poses.append(Pose(values[i], values[i + 1], values[i + 2]))
        return poses


class MapCanvas(QWidget):
    pointSelected = pyqtSignal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(700, 1000)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.map_info: Optional[MapInfo] = None
        self.map_array: Optional[np.ndarray] = None
        self.map_pixmap: Optional[QPixmap] = None
        self.start_pose: Optional[Pose] = None
        self.goal_pose: Optional[Pose] = None
        self.robot_pose: Optional[Pose] = None
        self.path: List[Pose] = []
        self.select_mode = "goal"  # start / goal
        self.show_grid = False
        self.zoom_factor = 1.0
        self.min_zoom = 0.2
        self.max_zoom = 8.0
        self.setMouseTracking(True)

    def set_map(self, map_info: MapInfo, map_array: np.ndarray):
        self.map_info = map_info
        self.map_array = map_array
        self.map_pixmap = self._build_pixmap(map_array)
        self.update()

    def _build_pixmap(self, arr: np.ndarray) -> QPixmap:
        # 手冊：SLAM / Path planning 圖層常見值為 +1 occupied, -1 empty, other unknown
        # GUI 顯示：黑=障礙物、白=空白、灰=未知
        h, w = arr.shape
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        occupied = arr == 1
        empty = arr == -1
        unknown = ~(occupied | empty)
        rgb[occupied]= (  0,   0,   0)
        rgb[empty]   = (255, 255, 255)
        rgb[unknown] = (170, 170, 170)

        # 地圖原始座標通常以左下角為 world origin 參考，QImage 以左上角起算，故翻轉 Y
        rgb = np.flipud(rgb).copy() # ERROR here!!!!!!

        # Sample 100x100 RGB noise
        # rgb = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)

        image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        
        #image = image.copy()
        return QPixmap.fromImage(image)

    def clear_ab(self):
        self.start_pose = None
        self.goal_pose = None
        self.path = []
        self.update()

    def set_robot_pose(self, pose: Optional[Pose]):
        self.robot_pose = pose
        self.update()

    def set_path(self, path: List[Pose]):
        self.path = path
        self.update()

    def world_to_map(self, x: float, y: float) -> Tuple[float, float]:
        if not self.map_info:
            return 0.0, 0.0
        mx = (x - self.map_info.orgx) / self.map_info.scale
        my = (y - self.map_info.orgy) / self.map_info.scale
        return mx, my

    def map_to_world(self, mx: float, my: float) -> Tuple[float, float]:
        if not self.map_info:
            return 0.0, 0.0
        x = self.map_info.orgx + mx * self.map_info.scale
        y = self.map_info.orgy + my * self.map_info.scale
        return x, y

    def _target_rect(self) -> QRectF:
        margin = 12.0
        base_w = max(10.0, self.width() - 2 * margin)
        base_h = max(10.0, self.height() - 2 * margin)
        draw_w = max(10.0, base_w * self.zoom_factor)
        draw_h = max(10.0, base_h * self.zoom_factor)
        left = margin + (base_w - draw_w) / 2.0
        top = margin + (base_h - draw_h) / 2.0
        return QRectF(left, top, draw_w, draw_h)

    def set_zoom(self, zoom: float):
        self.zoom_factor = max(self.min_zoom, min(self.max_zoom, float(zoom)))
        self.update()

    def zoom_in(self, step: float = 1.25):
        self.set_zoom(self.zoom_factor * step)

    def zoom_out(self, step: float = 1.25):
        self.set_zoom(self.zoom_factor / step)

    def reset_zoom(self):
        self.set_zoom(1.0)

    def wheelEvent(self, event):
        if self.map_pixmap is None:
            return
        delta = event.angleDelta().y()
        if delta > 0:
            self.zoom_in()
        elif delta < 0:
            self.zoom_out()
        event.accept()

    def world_to_widget(self, x: float, y: float) -> QPointF:
        if not self.map_info:
            return QPointF(0, 0)
        mx, my = self.world_to_map(x, y)
        rect = self._target_rect()
        sx = rect.width() / self.map_info.width
        sy = rect.height() / self.map_info.height
        px = rect.left() + mx * sx
        py = rect.top() + (self.map_info.height - my) * sy
        return QPointF(px, py)

    def widget_to_world(self, px: float, py: float) -> Tuple[float, float]:
        if not self.map_info:
            return 0.0, 0.0
        rect = self._target_rect()
        sx = self.map_info.width / rect.width()
        sy = self.map_info.height / rect.height()
        mx = (px - rect.left()) * sx
        my = self.map_info.height - (py - rect.top()) * sy
        mx = max(0.0, min(self.map_info.width - 1, mx))
        my = max(0.0, min(self.map_info.height - 1, my))
        return self.map_to_world(mx, my)

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton or not self.map_info:
            return
        rect = self._target_rect()
        if not rect.contains(event.pos()):
            return
        wx, wy = self.widget_to_world(event.x(), event.y())
        if self.select_mode == "start":
            self.start_pose = Pose(wx, wy, 0.0)
        else:
            self.goal_pose = Pose(wx, wy, 0.0)
        self.pointSelected.emit(wx, wy)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(38, 38, 38))
        rect = self._target_rect()

        if self.map_pixmap is None:
            painter.setPen(Qt.white)
            painter.drawText(self.rect(), Qt.AlignCenter, "尚未載入地圖")
            return

        painter.drawPixmap(rect.toRect(), self.map_pixmap)

        painter.setPen(QPen(QColor(90, 90, 90), 1))
        painter.drawRect(rect)

        if self.show_grid and self.map_info:
            painter.setPen(QPen(QColor(80, 80, 80), 1, Qt.DotLine))
            for i in range(1, 10):
                x = rect.left() + rect.width() * i / 10.0
                y = rect.top() + rect.height() * i / 10.0
                painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
                painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))

        def draw_pose(pose: Pose, color: QColor, label: str, radius: int = 6):
            p = self.world_to_widget(pose.x, pose.y)
            painter.setPen(QPen(color, 2))
            painter.setBrush(color)
            painter.drawEllipse(p, radius, radius)
            painter.setPen(Qt.white)
            painter.drawText(p + QPointF(8, -8), label)
            if abs(pose.a) <= math.pi:
                dx = math.cos(pose.a) * 20
                dy = -math.sin(pose.a) * 20
                painter.setPen(QPen(color, 2))
                painter.drawLine(p, p + QPointF(dx, dy))

        if self.path and len(self.path) >= 2:
            painter.setPen(QPen(QColor(0, 255, 255), 2))
            prev = self.world_to_widget(self.path[0].x, self.path[0].y)
            for pose in self.path[1:]:
                cur = self.world_to_widget(pose.x, pose.y)
                painter.drawLine(prev, cur)
                prev = cur

        if self.start_pose:
            draw_pose(self.start_pose, QColor(255, 215, 0), "A")
        if self.goal_pose:
            draw_pose(self.goal_pose, QColor(255, 80, 80), "B")
        if self.robot_pose:
            draw_pose(self.robot_pose, QColor(80, 220, 120), "Robot", radius=7)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AMR GUI - Firmware Manual v1.8.7 by ChatGPT web")
        self.resize(1400, 900)

        self.client: Optional[AMRClient] = None
        self.map_info: Optional[MapInfo] = None

        self.canvas = MapCanvas()
        self.canvas.pointSelected.connect(self.on_map_point_selected)
        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)

        splitter = QSplitter(Qt.Horizontal)
        root.addWidget(splitter)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(self.canvas, stretch=1)
        splitter.addWidget(left)

        right = QWidget()
        right.setMinimumWidth(380)
        panel = QVBoxLayout(right)
        splitter.addWidget(right)
        splitter.setSizes([1000, 400])

        conn_box = QGroupBox("連線 / 地圖")
        conn_form = QFormLayout(conn_box)
        self.ip_edit = QLineEdit("172.16.50.30")
        self.port_edit = QSpinBox()
        self.port_edit.setRange(1, 65535)
        self.port_edit.setValue(6660)
        self.mac_edit = QLineEdit("e8:99:c4:c0:97:00")
        self.map_index_edit = QSpinBox()
        self.map_index_edit.setRange(0, 69)
        self.map_index_edit.setValue(0)
        self.map_layers_edit = QLineEdit("10,30,50")
        self.show_grid_check = QCheckBox("顯示格線")
        self.show_grid_check.stateChanged.connect(self.on_show_grid_changed)
        self.zoom_label = QLabel("100%")
        conn_form.addRow("IP", self.ip_edit)
        conn_form.addRow("Port", self.port_edit)
        conn_form.addRow("MAC", self.mac_edit)
        conn_form.addRow("Map index", self.map_index_edit)
        conn_form.addRow("Job map layers", self.map_layers_edit)
        conn_form.addRow("選項", self.show_grid_check)

        btn_grid = QGridLayout()
        self.btn_load_map = QPushButton("載入地圖")
        self.btn_pose = QPushButton("讀取機器位置")
        self.btn_path = QPushButton("讀取規劃路徑")
        self.btn_stop = QPushButton("Stop")
        self.btn_zoom_in = QPushButton("放大 +")
        self.btn_zoom_out = QPushButton("縮小 -")
        self.btn_zoom_reset = QPushButton("1:1")
        btn_grid.addWidget(self.btn_load_map, 0, 0)
        btn_grid.addWidget(self.btn_pose, 0, 1)
        btn_grid.addWidget(self.btn_path, 1, 0)
        btn_grid.addWidget(self.btn_stop, 1, 1)
        # btn_grid.addWidget(self.btn_zoom_in, 2, 0)
        # btn_grid.addWidget(self.btn_zoom_out, 2, 1)
        # btn_grid.addWidget(self.btn_zoom_reset, 3, 0)
        # btn_grid.addWidget(self.zoom_label, 3, 1)
        conn_form.addRow(btn_grid)
        panel.addWidget(conn_box)

        ab_box = QGroupBox("A / B 指定")
        ab_form = QFormLayout(ab_box)
        self.start_edit = QLineEdit()
        self.goal_edit = QLineEdit()
        self.goal_angle_edit = QLineEdit("999")
        self.job_name_edit = QLineEdit("Job-A_to_B")
        self.data_edit = QLineEdit("")
        ab_form.addRow("A 點", self.start_edit)
        ab_form.addRow("B 點", self.goal_edit)
        ab_form.addRow("B 朝向角(rad)", self.goal_angle_edit)
        ab_form.addRow("Job name", self.job_name_edit)
        ab_form.addRow("data", self.data_edit)

        ab_btns = QGridLayout()
        self.btn_pick_a = QPushButton("地圖選 A")
        self.btn_pick_b = QPushButton("地圖選 B")
        self.btn_use_robot_as_a = QPushButton("Robot -> A")
        self.btn_clear_ab = QPushButton("清除 A/B")
        ab_btns.addWidget(self.btn_pick_a, 0, 0)
        ab_btns.addWidget(self.btn_pick_b, 0, 1)
        ab_btns.addWidget(self.btn_use_robot_as_a, 1, 0)
        ab_btns.addWidget(self.btn_clear_ab, 1, 1)
        ab_form.addRow(ab_btns)
        panel.addWidget(ab_box)

        send_box = QGroupBox("任務")
        send_layout = QVBoxLayout(send_box)
        self.btn_send = QPushButton("送出 Move to target")
        self.btn_send.setMinimumHeight(42)
        send_layout.addWidget(self.btn_send)
        note = QLabel(
            "說明：依手冊，Move to target(cmd=100) 實際以機器目前位置為起點，\n"
            "此 GUI 的 A 點主要是操作標記；真正送給機器的是 B 點 target[0]。"
        )
        note.setWordWrap(True)
        send_layout.addWidget(note)
        panel.addWidget(send_box)

        status_box = QGroupBox("狀態 / Log")
        status_layout = QVBoxLayout(status_box)
        self.status_label = QLabel("未連線")
        self.status_label.setWordWrap(True)
        self.log_edit = QPlainTextEdit()
        self.log_edit.setReadOnly(True)
        status_layout.addWidget(self.status_label)
        status_layout.addWidget(self.log_edit)
        panel.addWidget(status_box, stretch=1)

        self.btn_load_map.clicked.connect(self.load_map)
        self.btn_pose.clicked.connect(self.fetch_pose)
        self.btn_path.clicked.connect(self.fetch_path)
        self.btn_stop.clicked.connect(self.stop_job)
        self.btn_pick_a.clicked.connect(lambda: self.set_pick_mode("start"))
        self.btn_pick_b.clicked.connect(lambda: self.set_pick_mode("goal"))
        self.btn_use_robot_as_a.clicked.connect(self.use_robot_as_a)
        self.btn_clear_ab.clicked.connect(self.clear_ab)
        self.btn_send.clicked.connect(self.send_move_job)
        self.btn_zoom_in.clicked.connect(self.zoom_in)
        self.btn_zoom_out.clicked.connect(self.zoom_out)
        self.btn_zoom_reset.clicked.connect(self.reset_zoom)
        self.update_zoom_label()

    def log(self, msg: str):
        self.log_edit.appendPlainText(msg)

    def show_error(self, title: str, exc: Exception):
        QMessageBox.critical(self, title, str(exc))
        self.log(f"[ERROR] {title}: {exc}")

    def build_client(self) -> AMRClient:
        self.client = AMRClient(
            ip=self.ip_edit.text(),
            port=self.port_edit.value(),
            mac=self.mac_edit.text(),
        )
        return self.client

    def parse_pose_text(self, text: str) -> Pose:
        parts = [p.strip() for p in text.split(",") if p.strip()]
        if len(parts) < 2:
            raise ValueError("座標格式請輸入 x,y 或 x,y,a")
        x = float(parts[0])
        y = float(parts[1])
        a = float(parts[2]) if len(parts) >= 3 else 0.0
        return Pose(x, y, a)

    def parse_map_layers(self) -> List[int]:
        txt = self.map_layers_edit.text().strip()
        if not txt:
            return []
        return [int(x.strip()) for x in txt.split(",") if x.strip()]

    def on_show_grid_changed(self, state: int):
        self.canvas.show_grid = state == Qt.Checked
        self.canvas.update()

    def update_zoom_label(self):
        self.zoom_label.setText(f"{self.canvas.zoom_factor * 100:.0f}%")

    def zoom_in(self):
        self.canvas.zoom_in()
        self.update_zoom_label()

    def zoom_out(self):
        self.canvas.zoom_out()
        self.update_zoom_label()

    def reset_zoom(self):
        self.canvas.reset_zoom()
        self.update_zoom_label()

    def on_map_point_selected(self, x: float, y: float):
        pose_text = f"{x:.3f}, {y:.3f}, 0.000"
        if self.canvas.select_mode == "start":
            self.start_edit.setText(pose_text)
            self.log(f"A 點設定為 ({x:.3f}, {y:.3f})")
        else:
            current_a = self.goal_angle_edit.text().strip()
            try:
                a = float(current_a)
            except ValueError:
                a = 999.0
            self.goal_edit.setText(f"{x:.3f}, {y:.3f}, {a:.3f}")
            if self.canvas.goal_pose:
                self.canvas.goal_pose.a = a
            self.log(f"B 點設定為 ({x:.3f}, {y:.3f}), a={a:.3f}")

    def set_pick_mode(self, mode: str):
        self.canvas.select_mode = mode
        self.status_label.setText("目前模式：地圖選 A 點" if mode == "start" else "目前模式：地圖選 B 點")

    def clear_ab(self):
        self.canvas.clear_ab()
        self.start_edit.clear()
        self.goal_edit.clear()
        self.log("已清除 A / B")

    def use_robot_as_a(self):
        try:
            client = self.client or self.build_client()
            pose = client.get_robot_pose()
            self.canvas.start_pose = pose
            self.canvas.set_robot_pose(pose)
            self.start_edit.setText(f"{pose.x:.3f}, {pose.y:.3f}, {pose.a:.3f}")
            self.canvas.update()
            self.log(f"使用機器目前位置作為 A: ({pose.x:.3f}, {pose.y:.3f}, {pose.a:.3f})")
        except Exception as exc:
            self.show_error("讀取機器位置失敗", exc)

    def load_map(self):
        try:
            client = self.build_client()
            self.map_info = client.get_map_info()
            map_index = self.map_index_edit.value()
            arr = client.get_map(map_index, self.map_info)
            self.canvas.set_map(self.map_info, arr)
            self.canvas.reset_zoom()
            self.update_zoom_label()
            self.status_label.setText(
                f"地圖載入完成 | size={self.map_info.width}x{self.map_info.height}, "
                f"org=({self.map_info.orgx:.3f},{self.map_info.orgy:.3f}), scale={self.map_info.scale:.4f}"
            )
            self.log(
                f"載入地圖成功 index={map_index}, size={self.map_info.width}x{self.map_info.height}, "
                f"org=({self.map_info.orgx:.3f},{self.map_info.orgy:.3f}), scale={self.map_info.scale:.4f}"
            )
        except Exception as exc:
            self.show_error("載入地圖失敗", exc)

    def fetch_pose(self):
        try:
            client = self.client or self.build_client()
            pose = client.get_robot_pose()
            self.canvas.set_robot_pose(pose)
            self.status_label.setText(client.get_status_summary())
            self.log(f"Robot pose=({pose.x:.3f}, {pose.y:.3f}, {pose.a:.3f})")
        except Exception as exc:
            self.show_error("讀取機器狀態失敗", exc)

    def fetch_path(self):
        try:
            client = self.client or self.build_client()
            path = client.get_plan_path()
            self.canvas.set_path(path)
            self.log(f"讀取規劃路徑成功，共 {len(path)} 點")
        except Exception as exc:
            self.show_error("讀取規劃路徑失敗", exc)

    def stop_job(self):
        try:
            client = self.client or self.build_client()
            result = client.stop_job()
            self.log(f"送出 Stop，回傳：{result}")
            self.status_label.setText(f"Stop result: {result}")
        except Exception as exc:
            self.show_error("Stop 失敗", exc)

    def send_move_job(self):
        try:
            client = self.client or self.build_client()
            if self.goal_edit.text().strip():
                goal = self.parse_pose_text(self.goal_edit.text().strip())
            elif self.canvas.goal_pose is not None:
                goal = self.canvas.goal_pose
            else:
                raise ValueError("請先指定 B 點")

            angle_text = self.goal_angle_edit.text().strip()
            goal.a = float(angle_text)
            self.canvas.goal_pose = goal
            map_layers = self.parse_map_layers()
            job_name = self.job_name_edit.text().strip() or "Job-A_to_B"
            data_text = self.data_edit.text().strip()

            result = client.set_job_move_to_target(goal, map_layers, job_name, data_text)
            self.log(
                f"送出 Move to target: target=({goal.x:.3f},{goal.y:.3f},{goal.a:.3f}), "
                f"maps={map_layers}, name={job_name}, result={result}"
            )
            self.status_label.setText(f"set_job result: {result}")

            # 送完任務後嘗試刷新位置與路徑（若控制器尚未產生路徑，失敗可忽略）
            try:
                pose = client.get_robot_pose()
                self.canvas.set_robot_pose(pose)
            except Exception:
                pass
            try:
                path = client.get_plan_path()
                self.canvas.set_path(path)
                self.log(f"規劃路徑已更新，共 {len(path)} 點")
            except Exception as exc:
                self.log(f"尚未取得路徑或控制器未回傳：{exc}")
        except Exception as exc:
            self.show_error("送出 Move to target 失敗", exc)


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
