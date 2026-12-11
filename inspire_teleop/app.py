"""Graphical app: connect, test, calibrate and teleoperate the hand from one window."""

from __future__ import annotations

import math
import re
import sys
import time
import traceback
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import (
    QObject,
    QPointF,
    QProcess,
    QProcessEnvironment,
    QRectF,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QColor, QFont, QIcon, QImage, QPainter, QPalette, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .calibration_flow import STEPS, CalibrationFlow
from .cameras import CameraInfo, list_cameras, pick
from .demos import list_episodes, load_settings, save_setting
from .driver import (
    FINGERS,
    NO_REPLY_HINT,
    NUM_DOF,
    ModbusError,
    describe_errors,
    find_ch340_ports,
    list_serial_ports,
)
from .latency import analyze
from .policy import DEFAULT_ACTION_STEPS, Model, find_models, trial_counts
from .rl import DEFAULT_RL_STEPS, RLProgress, RLRun, find_runs, train_command, watch_command
from .routines import SWEEP_SPEEDS, hand_check, step_sweep, write_step_csv
from .session import CALIBRATION_SAMPLES, Snapshot, TeleopSession
from .training import DEFAULT_STEPS, Progress, TrainingJob, find_uv, stop_tree, task_counts
from .twin import serial as twin_serial

ORANGE = QColor(255, 170, 0)
GREEN = QColor(80, 220, 100)
RED = QColor(230, 80, 70)
BLUE = QColor(90, 180, 255)
MUTED = "#9aa0a6"
FINGER_LABELS = ("Little", "Ring", "Middle", "Index", "Thumb\nbend", "Thumb\nrotate")
HISTORY_S = 10.0


class Bridge(QObject):
    """Carries messages from worker threads to the GUI thread."""

    message = Signal(str)
    routine_done = Signal(str)


class VideoView(QLabel):
    def __init__(self, placeholder: str = "Camera off", min_size: tuple[int, int] = (480, 360)):
        super().__init__(placeholder)
        self.placeholder = placeholder
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(*min_size)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet(f"background:#111; color:{MUTED}; font-size:16px; border-radius:6px;")

    def show_frame(self, frame: np.ndarray | None) -> None:
        if frame is None:
            self.setPixmap(QPixmap())
            self.setText(self.placeholder)
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        image = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self.setPixmap(
            QPixmap.fromImage(image).scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )


class TwinView(QLabel):
    """3D model of the hand posed from the measured angles; drag to rotate, scroll to zoom."""

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(300, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet(f"background:#000; color:{MUTED}; font-size:14px; border-radius:6px;")
        self.setWordWrap(True)
        self.setToolTip("Digital twin of the hand. Drag to rotate, scroll to zoom.")
        self.renderer = None
        self._drag = None
        self._shown: tuple | None = None
        try:
            from .twin.view import TwinRenderer

            self.renderer = TwinRenderer()
        except Exception as exc:  # no GPU/EGL, missing system libraries
            self.setText(f"3D view unavailable:\n{exc}")

    def show_angles(self, angles: np.ndarray) -> None:
        key = (tuple(np.round(angles)), self.width(), self.height())
        if self.renderer is None or key == self._shown:
            return
        self._shown = key
        rgb = np.ascontiguousarray(self.renderer.render(angles))
        h, w = rgb.shape[:2]
        image = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self.setPixmap(
            QPixmap.fromImage(image).scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def mousePressEvent(self, event) -> None:
        self._drag = event.position()

    def mouseReleaseEvent(self, event) -> None:
        self._drag = None

    def mouseMoveEvent(self, event) -> None:
        if self.renderer is None or self._drag is None:
            return
        delta = event.position() - self._drag
        self._drag = event.position()
        self.renderer.orbit(delta.x(), delta.y())
        self._shown = None

    def wheelEvent(self, event) -> None:
        if self.renderer is not None:
            self.renderer.zoom(event.angleDelta().y() / 120)
            self._shown = None

    def close_renderer(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


class FingerBars(QWidget):
    """Per-actuator closure: filled bar = webcam target, line = measured on the hand,
    blue ticks = predicted by the shadow twin."""

    def __init__(self):
        super().__init__()
        self.target: np.ndarray | None = None
        self.actual = np.full(NUM_DOF, np.nan)
        self.predicted = np.full(NUM_DOF, np.nan)
        self.lagging = np.zeros(NUM_DOF, dtype=bool)
        self.forces = np.full(NUM_DOF, np.nan)
        self.contact = np.zeros(NUM_DOF, dtype=bool)
        self.setMinimumSize(360, 220)
        self.setToolTip(
            "Orange bar: closure the webcam asks for. Green line: closure measured on the hand. "
            "Blue ticks: where the twin predicts the actuator should be by now; a red outline "
            "means the actuator stays behind that (an object or another finger in the way). "
            "F: fingertip force in grams, green when the finger touches something."
        )

    def update_values(self, snap: Snapshot) -> None:
        self.target, self.actual, self.forces = snap.target, snap.actual, snap.forces
        self.predicted, self.lagging = snap.predicted, snap.lagging
        self.contact = snap.contact
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        top, bottom = 44, h - 40
        slot = w / NUM_DOF
        bar_w = min(44.0, slot * 0.55)
        p.setPen(QColor(MUTED))
        p.setFont(QFont(self.font().family(), 8))
        p.drawText(
            QRectF(0, 0, w, 18),
            Qt.AlignmentFlag.AlignLeft,
            "Closure  (orange target, green measured, blue predicted, F force in g)",
        )
        for i in range(NUM_DOF):
            x = slot * i + (slot - bar_w) / 2
            frame = QRectF(x, top, bar_w, bottom - top)
            p.setPen(pg.mkPen(RED, width=2) if self.lagging[i] else QColor(70, 70, 70))
            p.setBrush(QColor(30, 30, 30))
            p.drawRoundedRect(frame, 4, 4)
            if self.target is not None:
                closure = 1 - self.target[i] / 1000
                fill = QRectF(x, bottom - closure * (bottom - top), bar_w, closure * (bottom - top))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(ORANGE)
                p.drawRoundedRect(fill, 4, 4)
            if not np.isnan(self.actual[i]):
                y = bottom - (1 - self.actual[i] / 1000) * (bottom - top)
                p.setPen(pg.mkPen(GREEN, width=3))
                p.drawLine(int(x - 5), int(y), int(x + bar_w + 5), int(y))
            if not np.isnan(self.predicted[i]):
                y = bottom - (1 - self.predicted[i] / 1000) * (bottom - top)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(BLUE)
                for edge, tip in ((x - 10, x - 2), (x + bar_w + 10, x + bar_w + 2)):
                    p.drawPolygon([QPointF(edge, y - 5), QPointF(tip, y), QPointF(edge, y + 5)])
            p.setPen(RED if self.lagging[i] else QColor(220, 220, 220))
            label_rect = QRectF(slot * i, bottom + 4, slot, 34)
            p.drawText(label_rect, Qt.AlignmentFlag.AlignHCenter, FINGER_LABELS[i])
            if not np.isnan(self.forces[i]):
                p.setPen(GREEN if self.contact[i] else QColor(MUTED))
                p.drawText(
                    QRectF(slot * i, 22, slot, 18),
                    Qt.AlignmentFlag.AlignHCenter,
                    f"F {self.forces[i]:.0f}",
                )
        p.end()


def _dot(color: str) -> str:
    return f"<span style='color:{color}; font-size:14px'>●</span>"


TRACKING_CAMERA, SCENE_CAMERA = "tracking_camera", "scene_camera"  # keys in settings.json


class MainWindow(QMainWindow):
    def __init__(self, calibration_path: Path, camera_index: int | None = None):
        """`camera_index` picks the tracking camera; None uses the one chosen last time."""
        super().__init__()
        self.setWindowTitle("Inspire Hand Teleop")
        self.resize(1400, 860)
        self.session = TeleopSession(calibration_path)
        self.bridge = Bridge()
        self.bridge.message.connect(self.log)
        self.bridge.routine_done.connect(self._routine_done)
        self.history: deque[tuple[float, float, float, float]] = deque()
        self._last_snapshot = Snapshot()
        self.latency_seconds = 10
        self._latency_end = 0.0
        self.flow = CalibrationFlow(self.session)
        self._flow_was_active = False

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.addLayout(self._build_main_area(), stretch=1)
        root.addWidget(self._build_sidebar())

        self._refresh_ports()
        self._choose_cameras(camera_index)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)
        self.log("Welcome. Follow steps 1-5 on the right, top to bottom.")
        if self.session.calibration_warning:
            self.log(self.session.calibration_warning)
        self._toggle_camera()

    # layout ---------------------------------------------------------------

    def _build_main_area(self) -> QVBoxLayout:
        layout = QVBoxLayout()
        self.flow_banner = QLabel()
        self.flow_banner.setWordWrap(True)
        self.flow_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.flow_banner.setStyleSheet(
            "background:#1f3a5a; color:white; font-size:20px; padding:10px; border-radius:6px;"
        )
        self.flow_banner.setVisible(False)
        layout.addWidget(self.flow_banner)
        self.video = VideoView()
        top = QHBoxLayout()
        top.addWidget(self.video, stretch=3)
        self.twin_view = TwinView() if twin_serial.twin_available() else None
        if self.twin_view is not None:
            top.addWidget(self.twin_view, stretch=2)
        layout.addLayout(top, stretch=3)

        bottom = QHBoxLayout()
        self.bars = FingerBars()
        bottom.addWidget(self.bars, stretch=1)

        plot_box = QVBoxLayout()
        header = QHBoxLayout()
        header.addWidget(QLabel("History"))
        self.plot_finger = QComboBox()
        self.plot_finger.addItems([f.replace("_", " ") for f in FINGERS])
        self.plot_finger.setCurrentIndex(FINGERS.index("index"))
        self.plot_finger.currentIndexChanged.connect(lambda _: self.history.clear())
        header.addWidget(self.plot_finger)
        header.addStretch()
        plot_box.addLayout(header)
        self.plot = pg.PlotWidget()
        self.plot.setBackground("#151515")
        self.plot.setYRange(0, 1000)
        self.plot.setXRange(-HISTORY_S, 0)
        self.plot.setLabel("left", "angle (0 closed, 1000 open)")
        self.plot.setLabel("bottom", "seconds")
        self.plot.addLegend(offset=(10, 10))
        self.curve_target = self.plot.plot(pen=pg.mkPen(ORANGE, width=2), name="webcam target")
        self.curve_actual = self.plot.plot(pen=pg.mkPen(GREEN, width=2), name="measured on hand")
        self.curve_predicted = self.plot.plot(
            pen=pg.mkPen(BLUE, width=1.5, style=Qt.PenStyle.DashLine), name="predicted by twin"
        )
        plot_box.addWidget(self.plot)
        bottom.addLayout(plot_box, stretch=1)
        layout.addLayout(bottom, stretch=2)
        return layout

    def _build_sidebar(self) -> QScrollArea:
        panel = QWidget()
        col = QVBoxLayout(panel)
        col.setSpacing(10)

        # 1. hand
        box = QGroupBox("1  Connect the hand")
        grid = QGridLayout(box)
        self.port_combo = QComboBox()
        refresh = QPushButton("↻")
        refresh.setFixedWidth(34)
        refresh.setToolTip("Rescan serial ports")
        refresh.clicked.connect(self._refresh_ports)
        self.mock_check = QCheckBox("Simulated hand (no hardware)")
        self.mock_check.toggled.connect(lambda on: self.port_combo.setEnabled(not on))
        self.connect_btn = QPushButton("Connect")
        self.connect_btn.clicked.connect(self._toggle_connection)
        self.hand_status = QLabel()
        grid.addWidget(QLabel("Port"), 0, 0)
        grid.addWidget(self.port_combo, 0, 1)
        grid.addWidget(refresh, 0, 2)
        grid.addWidget(self.mock_check, 1, 0, 1, 3)
        grid.addWidget(self.connect_btn, 2, 0, 1, 3)
        grid.addWidget(self.hand_status, 3, 0, 1, 3)
        col.addWidget(box)

        # 2. camera
        box = QGroupBox("2  Camera")
        grid = QGridLayout(box)
        self.camera_combo = QComboBox()
        self.camera_combo.setToolTip("The camera that films your hand; remembered by name.")
        self.camera_btn = QPushButton("Start camera")
        self.camera_btn.clicked.connect(self._toggle_camera)
        self.camera_status = QLabel()
        grid.addWidget(QLabel("Camera"), 0, 0)
        grid.addWidget(self.camera_combo, 0, 1)
        grid.addWidget(self.camera_btn, 1, 0, 1, 2)
        grid.addWidget(self.camera_status, 2, 0, 1, 2)
        col.addWidget(box)

        # 3. test
        box = QGroupBox("3  Test the hand")
        v = QVBoxLayout(box)
        hint = QLabel(
            "Open palm, nothing in or near the hand. Takes about 30 s: each finger closes and "
            "reopens in turn (check order and direction), then the hand zeroes its force "
            "sensors and moves by itself for about 15 s."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color:{MUTED}")
        self.test_btn = QPushButton("Test the hand")
        self.test_btn.setMinimumHeight(40)
        self.test_btn.clicked.connect(self._hand_test)
        v.addWidget(hint)
        v.addWidget(self.test_btn)

        self.advanced_check = QCheckBox("Advanced: measure response times")
        self.advanced_check.setStyleSheet(f"color:{MUTED}")
        v.addWidget(self.advanced_check)
        advanced = QWidget()
        av = QVBoxLayout(advanced)
        av.setContentsMargins(0, 0, 0, 0)
        step_hint = QLabel(
            "Steps each actuator 1000 → 200 → 1000 and measures dead time and 10–90 % rise "
            "time. Raw samples are saved as CSV."
        )
        step_hint.setWordWrap(True)
        step_hint.setStyleSheet(f"color:{MUTED}")
        self.step_finger_combo = QComboBox()
        self.step_finger_combo.addItems(["All actuators", *FINGERS])
        self.step_speed_combo = QComboBox()
        self.step_speed_combo.addItems(
            [f"Speeds {' / '.join(map(str, SWEEP_SPEEDS))}", "Speed slider only"]
        )
        step_row = QHBoxLayout()
        step_row.addWidget(self.step_finger_combo)
        step_row.addWidget(self.step_speed_combo)
        self.step_btn = QPushButton("Measure response times")
        self.step_btn.clicked.connect(self._step_test)
        av.addWidget(step_hint)
        av.addLayout(step_row)
        av.addWidget(self.step_btn)
        advanced.setVisible(False)
        self.advanced_check.toggled.connect(advanced.setVisible)
        v.addWidget(advanced)
        col.addWidget(box)

        # 4. calibrate
        box = QGroupBox("4  Calibrate to your hand")
        v = QVBoxLayout(box)
        self.calib_status = QLabel()
        self.calib_start_btn = QPushButton("Start calibration")
        self.calib_start_btn.setMinimumHeight(40)
        self.calib_start_btn.setToolTip(
            "Guides you through 5 poses (about 30 s). Each pose records by itself once your "
            "hand has been in view for 2 seconds; the calibration is saved at the end."
        )
        self.calib_start_btn.clicked.connect(self._start_calibration)

        self.flow_panel = QWidget()
        fv = QVBoxLayout(self.flow_panel)
        fv.setContentsMargins(0, 0, 0, 0)
        self.flow_steps = QLabel()
        self.flow_steps.setStyleSheet(f"color:{MUTED}")
        self.flow_title = QLabel()
        self.flow_title.setStyleSheet("font-size:15px; font-weight:bold;")
        self.flow_text = QLabel()
        self.flow_text.setWordWrap(True)
        self.calib_progress = QProgressBar()
        self.calib_progress.setRange(0, CALIBRATION_SAMPLES)
        self.calib_progress.setTextVisible(False)
        self.calib_progress.setFixedHeight(8)
        self.flow_msg = QLabel()
        self.flow_msg.setWordWrap(True)
        self.flow_msg.setStyleSheet("color:#ffaa00")
        flow_row = QHBoxLayout()
        self.flow_ready_btn = QPushButton("I'm ready")
        self.flow_ready_btn.clicked.connect(lambda: self.flow.ready())
        self.flow_back_btn = QPushButton("Back")
        self.flow_redo_btn = QPushButton("Redo")
        self.flow_skip_btn = QPushButton("Skip")
        self.flow_keep_btn = QPushButton("Keep anyway")
        self.flow_cancel_btn = QPushButton("Cancel")
        self.flow_back_btn.clicked.connect(lambda: self.flow.back())
        self.flow_redo_btn.clicked.connect(lambda: self.flow.redo())
        self.flow_skip_btn.clicked.connect(lambda: self.flow.skip())
        self.flow_keep_btn.clicked.connect(lambda: self.flow.accept())
        self.flow_cancel_btn.clicked.connect(self._cancel_calibration)
        for b in (
            self.flow_ready_btn,
            self.flow_back_btn,
            self.flow_redo_btn,
            self.flow_skip_btn,
            self.flow_keep_btn,
            self.flow_cancel_btn,
        ):
            flow_row.addWidget(b)
        for w in (self.flow_steps, self.flow_title, self.flow_text, self.calib_progress):
            fv.addWidget(w)
        fv.addWidget(self.flow_msg)
        fv.addLayout(flow_row)

        v.addWidget(self.calib_status)
        v.addWidget(self.calib_start_btn)
        v.addWidget(self.flow_panel)
        col.addWidget(box)

        # 5. teleoperate
        box = QGroupBox("5  Teleoperate")
        v = QVBoxLayout(box)
        self.teleop_btn = QPushButton("▶  Start teleoperation")
        self.teleop_btn.setMinimumHeight(48)
        self.teleop_btn.clicked.connect(self._toggle_teleop)
        self.open_btn = QPushButton("Open hand (stops teleoperation)")
        self.open_btn.clicked.connect(self._open_hand)
        self.latency_btn = QPushButton(f"Measure latency ({self.latency_seconds} s)")
        self.latency_btn.setToolTip(
            "With teleoperation running, open and close your whole hand fully, about once per "
            "second. Times each stage from camera frame to finger motion."
        )
        self.latency_btn.clicked.connect(self._latency_benchmark)
        v.addWidget(self.teleop_btn)
        v.addWidget(self.open_btn)
        v.addWidget(self.latency_btn)
        grid = QGridLayout()
        self.speed_slider = self._slider(grid, 0, "Speed", 100, 1000, self.session.speed)
        self.force_slider = self._slider(grid, 1, "Grip force", 100, 1000, self.session.force)
        self.smooth_slider = self._slider(grid, 2, "Smoothing", 0, 100, 46)
        self.speed_slider.sliderReleased.connect(self._apply_limits)
        self.force_slider.sliderReleased.connect(self._apply_limits)
        self.smooth_slider.valueChanged.connect(self._apply_smoothing)
        self._apply_smoothing(self.smooth_slider.value())
        v.addLayout(grid)
        cfg = self.session.pinch.config
        self.pinch_check = QCheckBox("Pinch assist (fixed grasp sequence)")
        self.pinch_check.setChecked(self.session.pinch.enabled)
        self.pinch_check.setToolTip(
            f"When you pinch thumb and index tips, the thumb first goes to bend "
            f"{cfg.thumb_bend} / rotate {cfg.thumb_rotate} with the index held at "
            f"{cfg.index_min} or more; then the index closes to {cfg.index_final}."
        )
        self.pinch_check.toggled.connect(self._toggle_pinch_assist)
        v.addWidget(self.pinch_check)
        self.pinch_status = QLabel()
        self.pinch_status.setStyleSheet(f"color:{MUTED}")
        v.addWidget(self.pinch_status)
        self.gentle_check = QCheckBox("Gentle grip: a finger stops closing at the limit")
        self.gentle_check.setToolTip(
            "The force sensors cannot tell a light object from a heavy one: use a low limit "
            "for soft or fragile things like an empty can or a plastic cup, a high one for "
            "heavy objects that would slip. Below about 80 g a finger can stop in mid-air: "
            "closing without an object read up to 76 g. Open your hand to release."
        )
        self.gentle_check.toggled.connect(self._toggle_gentle_grip)
        v.addWidget(self.gentle_check)
        gentle_grid = QGridLayout()
        self.gentle_slider = self._slider(
            gentle_grid, 0, "Limit (g)", 50, 1000, int(self.session.grip.grams)
        )
        self.gentle_slider.valueChanged.connect(self._set_grip_limit)
        v.addLayout(gentle_grid)
        self.grasp_status = QLabel()
        v.addWidget(self.grasp_status)
        self.lag_status = QLabel()
        self.lag_status.setWordWrap(True)
        self.lag_status.setToolTip(
            "A shadow twin gets the same commands as the hand and predicts where each actuator "
            "should be. An actuator that stays more than 150 units behind that for 0.3 s is "
            "blocked by something the twin does not know about."
        )
        v.addWidget(self.lag_status)
        self.log_check = QCheckBox("Log each teleoperation session to CSV")
        self.log_check.setToolTip(
            "Targets, measured and predicted angles, forces, contact and lag flags, one file "
            f"per session in {self.session.calibration_path.parent / 'logs'}"
        )
        self.log_check.toggled.connect(self._toggle_logging)
        self.log_check.setChecked(True)
        v.addWidget(self.log_check)
        col.addWidget(box)

        col.addWidget(
            self._section(
                "Imitation learning (steps 6–8)",
                "The hand learns to copy you: you teleoperate it while a camera records, and a "
                "policy is trained on those demonstrations to repeat them on the real hand.",
            )
        )

        # 6. demonstrations
        box = QGroupBox("6  Record demonstrations · imitation learning")
        v = QVBoxLayout(box)
        hint = QLabel(
            "Aim a second camera at the robot hand and the object. An episode saves that "
            "camera with the measured angles, forces and the commands sent to the hand, for "
            "imitation learning. The webcam that tracks you is not saved."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color:{MUTED}")
        v.addWidget(hint)
        grid = QGridLayout()
        self.scene_combo = QComboBox()
        self.scene_combo.setToolTip("The camera that films the robot hand; remembered by name.")
        self.scene_btn = QPushButton("Start scene camera")
        self.scene_btn.clicked.connect(self._toggle_scene_camera)
        grid.addWidget(QLabel("Scene camera"), 0, 0)
        grid.addWidget(self.scene_combo, 0, 1)
        grid.addWidget(self.scene_btn, 0, 2)
        self.task_edit = QLineEdit()
        self.task_edit.setPlaceholderText("e.g. pick up the Red Bull can")
        self.task_edit.setToolTip("Describes the episode; a policy can be trained per task.")
        grid.addWidget(QLabel("Task"), 1, 0)
        grid.addWidget(self.task_edit, 1, 1, 1, 2)
        v.addLayout(grid)
        self.scene_view = VideoView("Scene camera off", (320, 240))
        v.addWidget(self.scene_view)
        self.record_btn = QPushButton("●  Start episode")
        self.record_btn.setMinimumHeight(40)
        self.record_btn.clicked.connect(self._start_episode)
        v.addWidget(self.record_btn)
        row = QHBoxLayout()
        self.success_btn = QPushButton("Save: success")
        self.failed_btn = QPushButton("Save: failed")
        self.discard_btn = QPushButton("Discard")
        self.success_btn.setToolTip("Exported for training by default.")
        self.failed_btn.setToolTip("Kept with a label; the export skips it unless asked.")
        self.discard_btn.setToolTip("Delete this episode.")
        self.success_btn.clicked.connect(lambda: self._stop_episode(True))
        self.failed_btn.clicked.connect(lambda: self._stop_episode(False))
        self.discard_btn.clicked.connect(lambda: self._stop_episode(None))
        for b in (self.success_btn, self.failed_btn, self.discard_btn):
            row.addWidget(b)
        v.addLayout(row)
        self.record_status = QLabel()
        self.record_status.setWordWrap(True)
        v.addWidget(self.record_status)
        folder_row = QHBoxLayout()
        self.episodes_label = QLabel()
        self.episodes_label.setWordWrap(True)
        self.episodes_label.setStyleSheet(f"color:{MUTED}")
        self.folder_btn = QPushButton("Folder…")
        self.folder_btn.setToolTip("Choose where episodes are saved; the choice is remembered.")
        self.folder_btn.clicked.connect(self._choose_demo_dir)
        folder_row.addWidget(self.episodes_label, stretch=1)
        folder_row.addWidget(self.folder_btn)
        v.addLayout(folder_row)
        col.addWidget(box)

        # 7. training
        box = QGroupBox("7  Train from demonstrations · imitation learning")
        v = QVBoxLayout(box)
        hint = QLabel(
            "Trains an ACT policy (LeRobot) on the graphics card from the successful episodes "
            "of one task, to copy what you did: first the episodes are exported, then the "
            "training runs. Needs an "
            "NVIDIA graphics card. The first run downloads LeRobot and PyTorch (several GB)."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color:{MUTED}")
        v.addWidget(hint)
        grid = QGridLayout()
        self.train_task = QComboBox()
        self.train_steps = QSpinBox()
        self.train_steps.setRange(100, 1_000_000)
        self.train_steps.setSingleStep(10_000)
        self.train_steps.setValue(DEFAULT_STEPS)
        self.train_steps.setToolTip("LeRobot's default for ACT is 100 000 steps.")
        grid.addWidget(QLabel("Task"), 0, 0)
        grid.addWidget(self.train_task, 0, 1)
        grid.addWidget(QLabel("Steps"), 1, 0)
        grid.addWidget(self.train_steps, 1, 1)
        v.addLayout(grid)
        row = QHBoxLayout()
        self.train_btn = QPushButton("Train")
        self.train_btn.setMinimumHeight(36)
        self.train_btn.clicked.connect(self._start_training)
        self.train_stop_btn = QPushButton("Stop")
        self.train_stop_btn.clicked.connect(self._stop_training)
        row.addWidget(self.train_btn, stretch=2)
        row.addWidget(self.train_stop_btn, stretch=1)
        v.addLayout(row)
        self.train_progress = QProgressBar()
        self.train_progress.setTextVisible(False)
        self.train_progress.setFixedHeight(8)
        v.addWidget(self.train_progress)
        self.train_status = QLabel()
        self.train_status.setWordWrap(True)
        v.addWidget(self.train_status)
        self.loss_plot = pg.PlotWidget()
        self.loss_plot.setBackground("#151515")
        self.loss_plot.setFixedHeight(130)
        self.loss_plot.setLogMode(y=True)
        self.loss_plot.setLabel("left", "loss")
        self.loss_plot.setLabel("bottom", "step")
        self.loss_curve = self.loss_plot.plot(pen=pg.mkPen(ORANGE, width=2))
        self.loss_plot.setVisible(False)
        v.addWidget(self.loss_plot)
        col.addWidget(box)
        self.train_proc: QProcess | None = None
        self.train_job: TrainingJob | None = None
        self.train_phase = ""
        self.train_episodes = 0
        self.train_progress_data = Progress()
        self.train_tail: deque[str] = deque(maxlen=12)
        self._train_stopping = False
        self._count_episodes()

        # 8. run a policy
        box = QGroupBox("8  Run a policy · imitation learning")
        v = QVBoxLayout(box)
        hint = QLabel(
            "A policy from step 7 drives the hand from the scene camera; the webcam that tracks "
            "you does nothing. Set up the scene as in the recordings, turn on Gentle grip in "
            "step 5 to limit the force, hand the object over as you did then, and mark each "
            "try. Stop opens the hand."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color:{MUTED}")
        v.addWidget(hint)
        grid = QGridLayout()
        self.policy_combo = QComboBox()
        self.policy_combo.currentIndexChanged.connect(lambda _: self._count_trials())
        refresh = QPushButton("↻")
        refresh.setFixedWidth(32)
        refresh.setToolTip("Look for newly trained policies.")
        refresh.clicked.connect(self._find_models)
        grid.addWidget(QLabel("Policy"), 0, 0)
        grid.addWidget(self.policy_combo, 0, 1)
        grid.addWidget(refresh, 0, 2)
        self.policy_steps = QSpinBox()
        self.policy_steps.setRange(1, 100)
        self.policy_steps.setValue(DEFAULT_ACTION_STEPS)
        self.policy_steps.setSuffix(" frames")
        self.policy_steps.setToolTip(
            "ACT plans 100 actions (3.3 s) at once. It looks at the camera again after this "
            "many: 10 is every third of a second, fewer reacts faster."
        )
        grid.addWidget(QLabel("Look again every"), 1, 0)
        grid.addWidget(self.policy_steps, 1, 1, 1, 2)
        v.addLayout(grid)
        self.policy_btn = QPushButton("▶  Run policy")
        self.policy_btn.setMinimumHeight(40)
        self.policy_btn.clicked.connect(self._toggle_policy)
        v.addWidget(self.policy_btn)
        row = QHBoxLayout()
        self.trial_ok_btn = QPushButton("Try: success")
        self.trial_fail_btn = QPushButton("Try: failed")
        self.trial_ok_btn.setToolTip("Saves the result; the next try starts.")
        self.trial_fail_btn.setToolTip("Saves the result; the next try starts.")
        self.trial_ok_btn.clicked.connect(lambda: self._end_trial(True))
        self.trial_fail_btn.clicked.connect(lambda: self._end_trial(False))
        row.addWidget(self.trial_ok_btn)
        row.addWidget(self.trial_fail_btn)
        v.addLayout(row)
        self.policy_status = QLabel()
        self.policy_status.setWordWrap(True)
        v.addWidget(self.policy_status)
        self.trials_label = QLabel()
        self.trials_label.setWordWrap(True)
        self.trials_label.setStyleSheet(f"color:{MUTED}")
        v.addWidget(self.trials_label)
        col.addWidget(box)
        self._find_models()

        col.addWidget(
            self._section(
                "Reinforcement learning (step 9)",
                "The hand learns by trial and error in the simulation, without demonstrations: "
                "the can is handed over in thousands of ways and a policy is rewarded for "
                "grasping and holding it.",
            )
        )

        # 9. reinforcement learning in the twin
        box = QGroupBox("9  Train in simulation · reinforcement learning")
        v = QVBoxLayout(box)
        hint = QLabel(
            "Trains the can handover in thousands of MuJoCo twins at once on the graphics "
            "card; 100 million steps take about 13 hours on an RTX 4070 Laptop, and the "
            "computer is kept awake meanwhile. About every 10 minutes the policy is tested on "
            "handovers it never trained on. Not for the real hand yet: the policy uses where "
            "the can is, which only the simulation knows. Needs an NVIDIA graphics card."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color:{MUTED}")
        v.addWidget(hint)
        grid = QGridLayout()
        self.rl_steps = QSpinBox()
        self.rl_steps.setRange(1, 1000)
        self.rl_steps.setValue(DEFAULT_RL_STEPS // 1_000_000)
        self.rl_steps.setSuffix(" million")
        self.rl_steps.setToolTip("Simulated control steps in total, over all twins.")
        grid.addWidget(QLabel("Steps"), 0, 0)
        grid.addWidget(self.rl_steps, 0, 1)
        v.addLayout(grid)
        row = QHBoxLayout()
        self.rl_btn = QPushButton("Train in simulation")
        self.rl_btn.setMinimumHeight(36)
        self.rl_btn.clicked.connect(self._start_rl)
        self.rl_stop_btn = QPushButton("Stop")
        self.rl_stop_btn.setToolTip(
            "The policy is saved at every test (about every 10 minutes) and kept."
        )
        self.rl_stop_btn.clicked.connect(self._stop_rl)
        row.addWidget(self.rl_btn, stretch=2)
        row.addWidget(self.rl_stop_btn, stretch=1)
        v.addLayout(row)
        self.rl_progress = QProgressBar()
        self.rl_progress.setTextVisible(False)
        self.rl_progress.setFixedHeight(8)
        v.addWidget(self.rl_progress)
        self.rl_status = QLabel()
        self.rl_status.setWordWrap(True)
        v.addWidget(self.rl_status)
        self.rl_plot = pg.PlotWidget()
        self.rl_plot.setBackground("#151515")
        self.rl_plot.setFixedHeight(130)
        self.rl_plot.setYRange(0, 100)
        self.rl_plot.setLabel("left", "held %")
        self.rl_plot.setLabel("bottom", "million steps")
        self.rl_curve = self.rl_plot.plot(
            pen=pg.mkPen(ORANGE, width=2), symbol="o", symbolSize=5, symbolBrush=ORANGE
        )
        self.rl_plot.setVisible(False)
        v.addWidget(self.rl_plot)
        grid = QGridLayout()
        self.rl_run_combo = QComboBox()
        self.rl_run_combo.currentIndexChanged.connect(lambda _: self._show_rl_run())
        refresh = QPushButton("↻")
        refresh.setFixedWidth(32)
        refresh.setToolTip("Look for new training runs.")
        refresh.clicked.connect(self._find_rl_runs)
        grid.addWidget(QLabel("Result"), 0, 0)
        grid.addWidget(self.rl_run_combo, 0, 1)
        grid.addWidget(refresh, 0, 2)
        v.addLayout(grid)
        self.rl_watch_btn = QPushButton("Watch in the twin")
        self.rl_watch_btn.setToolTip(
            "Opens the MuJoCo viewer and plays the policy on the test handovers in real time."
        )
        self.rl_watch_btn.clicked.connect(self._watch_rl)
        v.addWidget(self.rl_watch_btn)
        self.rl_result = QLabel()
        self.rl_result.setWordWrap(True)
        self.rl_result.setStyleSheet(f"color:{MUTED}")
        v.addWidget(self.rl_result)
        col.addWidget(box)
        self.rl_proc: QProcess | None = None
        self.rl_watch_proc: QProcess | None = None
        self._watch_partial = ""
        self.rl_progress_data = RLProgress()
        self.rl_tail: deque[str] = deque(maxlen=12)
        self._rl_stopping = False
        self._find_rl_runs()

        # status + log
        self.stats = QLabel()
        self.stats.setStyleSheet("font-family: monospace;")
        col.addWidget(self.stats)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMinimumHeight(140)
        self.log_view.setStyleSheet("font-family: monospace; font-size: 11px;")
        col.addWidget(self.log_view, stretch=1)

        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scrollbar_w = scroll.verticalScrollBar().sizeHint().width()
        scroll.setFixedWidth(max(400, panel.sizeHint().width() + scrollbar_w + 8))
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        return scroll

    def _section(self, title: str, text: str) -> QLabel:
        label = QLabel(
            f"<span style='color:{ORANGE.name()}; font-weight:600'>{title}</span><br>"
            f"<span style='color:{MUTED}'>{text}</span>"
        )
        label.setWordWrap(True)
        label.setContentsMargins(2, 8, 2, 0)
        return label

    def _slider(self, grid: QGridLayout, row: int, name: str, lo: int, hi: int, value: int):
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(lo, hi)
        slider.setValue(value)
        label = QLabel(str(value))
        label.setFixedWidth(36)
        slider.valueChanged.connect(lambda v: label.setText(str(v)))
        grid.addWidget(QLabel(name), row, 0)
        grid.addWidget(slider, row, 1)
        grid.addWidget(label, row, 2)
        return slider

    # actions --------------------------------------------------------------

    def log(self, text: str) -> None:
        self.log_view.appendPlainText(f"{time.strftime('%H:%M:%S')}  {text}")
        self.log_view.verticalScrollBar().setValue(self.log_view.verticalScrollBar().maximum())

    def _refresh_ports(self) -> None:
        ch340 = set(find_ch340_ports())
        ports = sorted(list_serial_ports(), key=lambda p: p.device not in ch340)
        self.port_combo.clear()
        for p in ports:
            label = f"{p.device}  (Inspire adapter)" if p.device in ch340 else p.device
            self.port_combo.addItem(label, p.device)
        if not ports:
            self.port_combo.addItem("no serial ports found", None)
            self.mock_check.setChecked(True)

    def _toggle_connection(self) -> None:
        if self.session.hand is not None:
            self.session.disconnect()
            self.log("Disconnected (hand opened).")
            return
        mock = self.mock_check.isChecked()
        port = None if mock else self.port_combo.currentData()
        try:
            hand_id = self.session.connect(port, mock)
        except ModbusError as exc:
            self.log(f"Connection failed: {exc}")
            if "got 0" in str(exc):
                self.log(NO_REPLY_HINT)
            return
        except (ValueError, OSError) as exc:
            self.log(f"Connection failed: {exc}")
            return
        except Exception as exc:  # serial.SerialException (permissions, unplugged)
            self.log(f"Cannot open {port}: {exc}")
            return
        self.log(f"Connected to hand id {hand_id} ({'simulated' if mock else port}).")
        self._log_errors()

    def _log_errors(self) -> None:
        hand = self.session.hand
        if hand is None:
            return
        try:
            errors = hand.get_errors()
            temps = hand.get_temperatures()
        except ModbusError as exc:
            self.log(f"Could not read status: {exc}")
            return
        bad = [f"{f}: {describe_errors(e)}" for f, e in zip(FINGERS, errors, strict=True) if e]
        self.log("Error flags: " + ("; ".join(bad) if bad else "none"))
        self.log("Temperatures (C): " + ", ".join(str(t) for t in temps))

    def _toggle_camera(self) -> None:
        if self.session.camera is not None:
            self.session.stop_camera()
            self.log("Camera stopped.")
            return
        camera: CameraInfo = self.camera_combo.currentData()
        try:
            self.session.start_camera(camera.index)
        except RuntimeError as exc:
            self.log(f"Camera error: {exc}")
            return
        save_setting(self._config_dir, TRACKING_CAMERA, camera.key)
        self.log(f"Camera {camera.label} started.")

    def _toggle_scene_camera(self) -> None:
        if self.session.scene_camera is not None:
            self.session.stop_scene_camera()
            self.log("Scene camera stopped.")
            return
        camera: CameraInfo = self.scene_combo.currentData()
        tracking: CameraInfo = self.camera_combo.currentData()
        if self.session.camera is not None and camera.index == tracking.index:
            self.log(f"{camera.label} already tracks your hand; pick the other camera.")
            return
        try:
            self.session.start_scene_camera(camera.index, camera.label)
        except RuntimeError as exc:
            self.log(f"Scene camera error: {exc}")
            return
        save_setting(self._config_dir, SCENE_CAMERA, camera.key)
        self.log(f"Scene camera {camera.label} started.")

    @property
    def _config_dir(self) -> Path:
        return self.session.calibration_path.parent

    def _choose_cameras(self, tracking_index: int | None) -> None:
        """Fill both camera lists and select the cameras chosen last time, by name."""
        cameras = list_cameras()
        for combo in (self.camera_combo, self.scene_combo):
            combo.clear()
            for camera in cameras:
                combo.addItem(camera.label, camera)
        settings = load_settings(self._config_dir)
        tracking = next((c for c in cameras if c.index == tracking_index), None)
        tracking = tracking or pick(cameras, settings.get(TRACKING_CAMERA))
        scene = pick(
            cameras, settings.get(SCENE_CAMERA), avoid=tracking.index if tracking else None
        )
        for combo, camera in ((self.camera_combo, tracking), (self.scene_combo, scene)):
            if camera is not None:
                combo.setCurrentIndex(cameras.index(camera))

    def _start_episode(self) -> None:
        folder = self.session.start_episode(self.task_edit.text())
        if folder is not None:
            self.log(f"Recording {folder.name}: {self.task_edit.text().strip()}")

    def _stop_episode(self, success: bool | None) -> None:
        name = Path(self.session.episode.folder).name if self.session.episode else ""
        folder = self.session.stop_episode(success)
        if folder is not None:
            self.log(f"Saved {name} as {'success' if success else 'failed'} in {folder.parent}")
        elif name:
            self.log(f"Discarded {name}.")
        self._count_episodes()

    def _choose_demo_dir(self) -> None:
        current = self.session.demo_dir
        start = current if current.exists() else current.parent
        chosen = QFileDialog.getExistingDirectory(self, "Save demonstrations in", str(start))
        if not chosen:
            return
        if not self.session.set_demo_dir(Path(chosen)):
            self.log("Stop the episode before changing the folder.")
            return
        self.log(f"Demonstrations are saved in {chosen}")
        self._count_episodes()

    def _count_episodes(self) -> None:
        episodes = list_episodes(self.session.demo_dir)
        good = sum(1 for e in episodes if e["success"])
        self.episodes_label.setText(
            f"{len(episodes)} episodes saved ({good} success, {len(episodes) - good} failed) "
            f"in {self.session.demo_dir}"
        )
        current = self.train_task.currentData()
        self.train_task.clear()
        for task, n in task_counts(self.session.demo_dir).items():
            self.train_task.addItem(f"{task} ({n} episodes)", task)
        if current is not None and (i := self.train_task.findData(current)) >= 0:
            self.train_task.setCurrentIndex(i)

    # training ---------------------------------------------------------------

    def _start_training(self) -> None:
        task = self.train_task.currentData()
        if task is None or self.train_proc is not None:
            return
        uv = find_uv()
        if uv is None:
            self.log("Training needs uv; install it from https://docs.astral.sh/uv/")
            return
        self.train_job = TrainingJob(
            task,
            self.session.demo_dir,
            steps=self.train_steps.value(),
            stamp=time.strftime("%Y%m%d_%H%M%S"),
        )
        self.train_job.clear_dataset()
        self.train_episodes = task_counts(self.session.demo_dir).get(task, 0)
        self.train_progress_data = Progress()
        self.loss_curve.setData([], [])
        self.loss_plot.setVisible(False)
        self._train_stopping = False
        self._uv = uv
        self.log(f"Exporting the episodes of '{task}' to {self.train_job.dataset}")
        self._run_training_step("export", self.train_job.export_command(uv))

    def _run_training_step(self, phase: str, command: list[str]) -> None:
        self.train_phase = phase
        self.train_tail.clear()
        proc = QProcess(self)
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        proc.setProcessEnvironment(env)
        proc.readyReadStandardOutput.connect(self._training_output)
        proc.finished.connect(self._training_finished)
        proc.errorOccurred.connect(self._training_error)
        self.train_proc = proc
        proc.start(command[0], command[1:])
        self._update_training()

    def _training_output(self) -> None:
        if self.train_proc is None:
            return
        text = bytes(self.train_proc.readAllStandardOutput().data()).decode(errors="replace")
        self.train_progress_data.feed(text)
        self.train_tail.extend(line for line in re.split(r"[\r\n]+", text) if line.strip())

    def _training_finished(self, code: int, status: QProcess.ExitStatus) -> None:
        self._training_output()
        self.train_proc = None
        job = self.train_job
        assert job is not None
        if self._train_stopping:
            self.log("Training stopped.")
        elif code != 0 or status != QProcess.ExitStatus.NormalExit:
            self.log(f"The {self.train_phase} step failed (exit code {code}). Last output:")
            for line in self.train_tail:
                self.log(f"  {line[-160:]}")
        elif self.train_phase == "export":
            self.log(f"Exported {self.train_progress_data.exported} episodes; training starts.")
            self._run_training_step("train", job.train_command(self._uv))
            return
        else:
            self.log(f"Training finished. The policy is in {job.model}")
            self._find_models()
        self.train_phase = ""

    def _training_error(self, error: QProcess.ProcessError) -> None:
        """A process that never started sends no `finished`."""
        if error != QProcess.ProcessError.FailedToStart or self.train_proc is None:
            return
        self.log(f"Could not start the {self.train_phase} step: {self.train_proc.errorString()}")
        self.train_proc = None
        self.train_phase = ""

    def _stop_training(self) -> None:
        if self.train_proc is not None:
            self._train_stopping = True
            stop_tree(self.train_proc.processId())

    def _update_training(self) -> None:
        running = self.train_proc is not None
        self.train_btn.setEnabled(not running and self.train_task.count() > 0)
        self.train_stop_btn.setEnabled(running)
        self.train_task.setEnabled(not running)
        self.train_steps.setEnabled(not running)
        p = self.train_progress_data
        if self.train_phase == "export":
            n = self.train_episodes
            self.train_progress.setRange(0, max(n, 1))
            self.train_progress.setValue(p.exported)
            text = f"{_dot('#ffaa00')} Exporting episode {p.exported}/{n}"
        elif self.train_phase == "train":
            self.train_progress.setRange(0, max(p.total_steps, 1))
            self.train_progress.setValue(p.step)
            if p.total_steps:
                text = f"{_dot('#ffaa00')} Training step {p.step:,}/{p.total_steps:,}"
            else:
                text = f"{_dot('#ffaa00')} Preparing the training (first run: downloads)…"
            if p.losses:
                text += f" · loss {p.losses[-1][1]:.3f}"
            if len(p.losses) >= 2:
                steps, losses = zip(*p.losses, strict=True)
                self.loss_curve.setData(list(steps), list(losses))
                self.loss_plot.setVisible(True)
        elif self.train_task.count() == 0:
            text = f"{_dot(MUTED)} Record successful episodes first"
        else:
            text = f"{_dot(MUTED)} Ready to train"
        self.train_status.setText(text)

    # reinforcement learning ---------------------------------------------------

    def _rl_process(self, command: list[str], output, finished) -> QProcess:
        proc = QProcess(self)
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        proc.setProcessEnvironment(env)
        proc.readyReadStandardOutput.connect(output)
        proc.finished.connect(finished)
        proc.start(command[0], command[1:])
        return proc

    def _start_rl(self) -> None:
        if self.rl_proc is not None:
            return
        uv = find_uv()
        if uv is None:
            self.log("Training in simulation needs uv; install it from https://docs.astral.sh/uv/")
            return
        steps = self.rl_steps.value() * 1_000_000
        self.rl_progress_data = RLProgress()
        self.rl_tail.clear()
        self.rl_curve.setData([], [])
        self.rl_plot.setVisible(False)
        self._rl_stopping = False
        self.log(f"Reinforcement learning in the twin: {steps:,} steps.")
        self.rl_proc = self._rl_process(
            train_command(uv, steps), self._rl_output, self._rl_finished
        )
        self.rl_proc.errorOccurred.connect(self._rl_error)
        self._update_rl()

    def _rl_output(self) -> None:
        if self.rl_proc is None:
            return
        text = bytes(self.rl_proc.readAllStandardOutput().data()).decode(errors="replace")
        before = len(self.rl_progress_data.evals)
        self.rl_progress_data.feed(text)
        self.rl_tail.extend(line for line in re.split(r"[\r\n]+", text) if line.strip())
        evals = self.rl_progress_data.evals
        if len(evals) > before:
            steps, held = evals[-1]
            self.log(f"Simulation test at {steps:.1f}M steps: {held:.0%} held.")

    def _rl_finished(self, code: int, status: QProcess.ExitStatus) -> None:
        self._rl_output()
        self.rl_proc = None
        if self._rl_stopping:
            self.log("Training in simulation stopped; the latest policy is kept.")
        elif code != 0 or status != QProcess.ExitStatus.NormalExit:
            self.log(f"Training in simulation failed (exit code {code}). Last output:")
            for line in self.rl_tail:
                self.log(f"  {line[-160:]}")
        else:
            self.log("Training in simulation finished.")
        self._find_rl_runs()

    def _rl_error(self, error: QProcess.ProcessError) -> None:
        if error != QProcess.ProcessError.FailedToStart or self.rl_proc is None:
            return
        self.log(f"Could not start the training in simulation: {self.rl_proc.errorString()}")
        self.rl_proc = None

    def _stop_rl(self) -> None:
        if self.rl_proc is not None:
            self._rl_stopping = True
            stop_tree(self.rl_proc.processId())

    def _update_rl(self) -> None:
        running = self.rl_proc is not None
        self.rl_btn.setEnabled(not running)
        self.rl_stop_btn.setEnabled(running)
        self.rl_steps.setEnabled(not running)
        self.rl_watch_btn.setEnabled(
            self.rl_run_combo.currentData() is not None and self.rl_watch_proc is None
        )
        p = self.rl_progress_data
        if not running:
            self.rl_status.setText(f"{_dot(MUTED)} Ready to train in simulation")
            return
        if p.iterations:
            self.rl_progress.setRange(0, p.iterations)
            self.rl_progress.setValue(p.iteration)
            text = (
                f"{_dot('#ffaa00')} Round {p.iteration}/{p.iterations} · {p.steps:.1f}M steps · "
                f"{p.rate:,} steps/s"
            )
            if p.evals:
                text += f" · last test {p.evals[-1][1]:.0%} held"
        elif "train" in p.targets:
            self.rl_progress.setRange(0, 0)
            ok, n = p.targets["train"]
            text = f"{_dot('#ffaa00')} {ok} of {n} handovers can be held; preparing the test set…"
        else:
            self.rl_progress.setRange(0, 0)
            text = (
                f"{_dot('#ffaa00')} Finding which handovers the hand can hold (first run: "
                "downloads, then about 15 minutes)…"
            )
        self.rl_status.setText(text)
        if p.evals:
            steps, held = zip(*p.evals, strict=True)
            self.rl_curve.setData(list(steps), [100 * h for h in held])
            self.rl_plot.setVisible(True)

    def _find_rl_runs(self) -> None:
        current = self.rl_run_combo.currentData()
        self.rl_run_combo.blockSignals(True)
        self.rl_run_combo.clear()
        for run in find_runs():
            self.rl_run_combo.addItem(run.label, run)
            if current is not None and run.path == current.path:
                self.rl_run_combo.setCurrentIndex(self.rl_run_combo.count() - 1)
        self.rl_run_combo.blockSignals(False)
        self._show_rl_run()

    def _show_rl_run(self) -> None:
        run: RLRun | None = self.rl_run_combo.currentData()
        if run is None:
            self.rl_result.setText("No result yet: train in simulation first.")
            return
        if run.best is None:
            self.rl_result.setText(f"Not tested yet · {run.path}")
            return
        text = (
            f"Best test: {run.best:.0%} of {run.episodes} new handovers held "
            f"(latest {run.latest:.0%})"
        )
        if run.cpu is not None:
            text += f" · on the CPU twin {run.cpu:.0%}"
        self.rl_result.setText(f"{text} · {run.path}")

    def _watch_rl(self) -> None:
        run: RLRun | None = self.rl_run_combo.currentData()
        if run is None or self.rl_watch_proc is not None:
            return
        uv = find_uv()
        if uv is None:
            self.log("Watching needs uv; install it from https://docs.astral.sh/uv/")
            return
        self.log(f"Playing {run.policy} in the MuJoCo viewer; close the viewer to stop.")
        self._watch_partial = ""
        self.rl_watch_proc = self._rl_process(
            watch_command(uv, run.policy), self._watch_output, self._watch_finished
        )

    def _watch_output(self) -> None:
        if self.rl_watch_proc is None:
            return
        text = bytes(self.rl_watch_proc.readAllStandardOutput().data()).decode(errors="replace")
        *lines, self._watch_partial = re.split(r"[\r\n]+", self._watch_partial + text)
        for line in lines:
            if line.startswith("handover "):
                self.log(line)

    def _watch_finished(self, code: int, status: QProcess.ExitStatus) -> None:
        self._watch_output()
        self.rl_watch_proc = None
        if code != 0 or status != QProcess.ExitStatus.NormalExit:
            self.log(f"The viewer stopped (exit code {code}).")

    # policy -----------------------------------------------------------------

    def _find_models(self) -> None:
        current = self.policy_combo.currentData()
        self.policy_combo.blockSignals(True)
        self.policy_combo.clear()
        for model in find_models():
            self.policy_combo.addItem(model.label, model)
            if current is not None and model.path == current.path:
                self.policy_combo.setCurrentIndex(self.policy_combo.count() - 1)
        self.policy_combo.blockSignals(False)
        self._count_trials()

    def _count_trials(self) -> None:
        model: Model | None = self.policy_combo.currentData()
        if model is None:
            self.trials_label.setText("No trained policy yet: train one in step 7.")
            return
        ok, failed = trial_counts(model)
        n = ok + failed
        rate = f" ({ok / n:.0%})" if n else ""
        self.trials_label.setText(
            f"{n} tries: {ok} success, {failed} failed{rate} · saved in {model.evaluation}"
        )

    def _toggle_policy(self) -> None:
        if self.session.policy is not None:
            self.session.stop_policy()
            self.log("Policy stopped; the hand opened.")
            return
        model: Model | None = self.policy_combo.currentData()
        if model is None:
            return
        uv = find_uv()
        if uv is None:
            self.log("Running a policy needs uv; install it from https://docs.astral.sh/uv/")
            return
        reason = self.session.start_policy(model, uv, self.policy_steps.value())
        if reason:
            self.log(f"Cannot run the policy: {reason}.")
            return
        self.log(f"Loading {model.label}; the hand opens and waits for the policy.")

    def _end_trial(self, success: bool) -> None:
        path = self.session.end_trial(success)
        if path is not None:
            self.log(f"Try saved as {'success' if success else 'failed'} in {path}")
            self._count_trials()

    def _update_policy(self, snap: Snapshot) -> None:
        running = bool(snap.policy)
        has_model = self.policy_combo.count() > 0
        can_run = snap.connected and snap.scene_on and not snap.busy and not snap.recording
        self.policy_btn.setEnabled(running or (can_run and has_model))
        self.policy_combo.setEnabled(not running)
        self.policy_steps.setEnabled(not running)
        for b in (self.trial_ok_btn, self.trial_fail_btn):
            b.setEnabled(snap.policy == "running")
        style = "font-size:14px; font-weight:bold;"
        if running:
            self.policy_btn.setText("■  Stop policy (opens the hand)")
            style += "background:#b3412f;"
        else:
            self.policy_btn.setText("▶  Run policy")
            if can_run and has_model:
                style += "background:#2e7d46;"
        self.policy_btn.setStyleSheet(style)
        if snap.policy == "loading":
            text = f"{_dot('#ffaa00')} Loading the policy on the graphics card…"
        elif snap.policy == "running":
            ms = "–" if math.isnan(snap.policy_ms) else f"{snap.policy_ms:.0f}"
            text = (
                f"{_dot('#e65046')} The policy drives the hand · try {snap.trial_seconds:.0f} s"
                f" · peak force {snap.trial_peak:.0f} g · {snap.policy_steps} actions · "
                f"slowest reply {ms} ms"
            )
        elif not has_model:
            text = f"{_dot(MUTED)} Train a policy first (step 7)"
        elif not snap.connected:
            text = f"{_dot(MUTED)} Connect the hand first"
        elif not snap.scene_on:
            text = f"{_dot(MUTED)} Start the scene camera (step 6)"
        else:
            text = f"{_dot('#50dc64')} Ready to run"
        self.policy_status.setText(text)

    def _hand_test(self) -> None:
        self.log("Hand test started. Keep the hand clear.")
        self.session.set_motion_limits(300, 300)
        self.session.run_routine(
            "hand test",
            lambda hand: hand_check(hand, report=self.bridge.message.emit),
            on_done=lambda exc: self.bridge.routine_done.emit(str(exc) if exc else ""),
        )

    def _step_test(self) -> None:
        choice = self.step_finger_combo.currentText()
        fingers = FINGERS if choice == "All actuators" else [choice]
        sweep = self.step_speed_combo.currentIndex() == 0
        speeds = SWEEP_SPEEDS if sweep else (self.speed_slider.value(),)
        self.session.set_motion_limits(self.speed_slider.value(), self.force_slider.value())
        out = (
            self.session.calibration_path.parent
            / "measurements"
            / f"step_response_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        )
        self.log(
            f"Measuring response times: {len(fingers)} actuator(s) at speed "
            f"{', '.join(map(str, speeds))}. Keep the hand free to move."
        )

        def routine(hand) -> None:
            rows = step_sweep(hand, fingers, speeds, report=self.bridge.message.emit)
            count = write_step_csv(out, rows)
            self.bridge.message.emit(f"Saved {count} samples to {out}")

        self.session.run_routine(
            "response test",
            routine,
            on_done=lambda exc: self.bridge.routine_done.emit(str(exc) if exc else ""),
        )

    def _routine_done(self, error: str) -> None:
        self.log(f"Routine failed: {error}" if error else "Routine finished.")
        try:
            self._apply_limits()
        except ModbusError:
            pass

    def _start_calibration(self) -> None:
        if self.session.teleop_on:
            self.session.set_teleop(False)
            self.log("Teleoperation paused for calibration.")
        self.flow.start()
        self.log("Calibration started: follow the instructions above the camera view.")
        self._update_controls(self.session.snapshot())

    def _cancel_calibration(self) -> None:
        self.flow.cancel()
        self.log(self.flow.message)

    def _update_calibration_flow(self, snap: Snapshot) -> None:
        flow = self.flow
        flow.tick(snap, time.monotonic())
        was_active, self._flow_was_active = self._flow_was_active, flow.active
        if was_active and flow.state == CalibrationFlow.DONE:
            self.log(flow.message)

        active = flow.active
        self.flow_panel.setVisible(active)
        self.calib_start_btn.setVisible(not active)
        self.calib_start_btn.setEnabled(snap.camera_on)
        self.calib_start_btn.setText(
            "Start calibration" if snap.camera_on else "Start the camera to calibrate"
        )
        self.flow_banner.setVisible(active)
        if flow.state == CalibrationFlow.DONE or (flow.state == flow.IDLE and flow.message):
            self.calib_status.setText(
                f"{_dot('#50dc64' if snap.calibrated else '#ffaa00')} {flow.message}"
            )
        else:
            self.calib_status.setText(
                f"{_dot('#50dc64')} Calibrated"
                if snap.calibrated
                else f"{_dot('#ffaa00')} Using default calibration: calibrate for best tracking"
            )
        if not active:
            return

        step = flow.step
        n = len(STEPS)
        self.flow_steps.setText(
            "  ".join(
                ("✓ " if i < flow.index else "● " if i == flow.index else "○ ") + s.title
                for i, s in enumerate(STEPS)
            )
        )
        optional = " (optional)" if step.optional else ""
        self.flow_title.setText(f"Step {flow.index + 1} of {n}: {step.title}{optional}")
        self.flow_text.setText(step.instruction)
        left = math.ceil(flow.seconds_left(time.monotonic()))
        status = {
            flow.READING: f"Read this and get into position. Countdown starts in {left} s.",
            flow.WAITING: "Show your hand to the camera.",
            flow.COUNTDOWN: f"Hold the pose… recording in {left}",
            flow.RECORDING: "Hold still — recording.",
            flow.CHECK: "Pose not clear enough: Redo, or Keep anyway (panel on the right).",
        }[flow.state]
        self.flow_banner.setText(f"{step.title}: {step.instruction}\n{status}")
        self.flow_msg.setText(flow.message if flow.state == flow.CHECK else status)
        self.flow_msg.setStyleSheet(f"color:{'#ffaa00' if flow.state == flow.CHECK else MUTED}")
        recording = flow.state == flow.RECORDING
        self.calib_progress.setValue(snap.calib_progress if recording else 0)
        self.flow_back_btn.setEnabled(flow.index > 0)
        self.flow_skip_btn.setVisible(step.optional)
        self.flow_keep_btn.setVisible(flow.state == flow.CHECK)
        self.flow_ready_btn.setVisible(flow.state == flow.READING)

    def _toggle_pinch_assist(self, on: bool) -> None:
        self.session.pinch.enabled = on
        self.log("Pinch assist on." if on else "Pinch assist off: thumb follows the webcam.")

    def _toggle_gentle_grip(self, on: bool) -> None:
        self.session.grip.enabled = on
        self.log(
            f"Gentle grip on: fingers stop closing at {self.session.grip.grams:.0f} g."
            if on
            else "Gentle grip off: fingers close as far as the webcam asks."
        )

    def _set_grip_limit(self, grams: int) -> None:
        self.session.grip.grams = float(grams)

    def _toggle_teleop(self) -> None:
        self.session.set_teleop(not self.session.teleop_on)
        self.log("Teleoperation started." if self.session.teleop_on else "Teleoperation paused.")

    def _latency_benchmark(self) -> None:
        if not self.session.start_latency_benchmark():
            self.log("Start teleoperation first, then measure latency.")
            return
        self._latency_end = time.monotonic() + self.latency_seconds
        self.log(
            f"Latency benchmark: open and close your whole hand fully, about once per second, "
            f"for {self.latency_seconds} s."
        )

    def _finish_latency_benchmark(self) -> None:
        self._latency_end = 0.0
        self.latency_btn.setText(f"Measure latency ({self.latency_seconds} s)")
        recorder = self.session.stop_latency_benchmark()
        if recorder is None:
            return
        for line in analyze(recorder).lines():
            self.log(line)
        out = (
            self.session.calibration_path.parent
            / "measurements"
            / f"latency_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        )
        recorder.save(out)
        self.log(f"Saved raw latency data to {out}")

    def _open_hand(self) -> None:
        try:
            self.session.open_hand()
            self.log("Hand opened; teleoperation stopped.")
        except ModbusError as exc:
            self.log(f"Open failed: {exc}")

    def _apply_limits(self) -> None:
        try:
            self.session.set_motion_limits(self.speed_slider.value(), self.force_slider.value())
        except ModbusError as exc:
            self.log(f"Could not set speed/force: {exc}")

    def _apply_smoothing(self, value: int) -> None:
        """0 = 6 Hz cutoff (raw, jittery) ... 100 = 0.3 Hz (very smooth, laggy); log scale."""
        self.session.filter.min_cutoff = 0.3 * 20 ** (1 - value / 100)

    def _toggle_logging(self, on: bool) -> None:
        folder = self.session.calibration_path.parent / "logs"
        self.session.set_auto_log(folder if on else None)
        if not on:
            self.log("CSV logging off.")

    # refresh --------------------------------------------------------------

    def _tick(self) -> None:
        snap = self.session.snapshot()
        if snap.frame is not self._last_snapshot.frame or not snap.camera_on:
            self.video.show_frame(snap.frame if snap.camera_on else None)
        if snap.connection_lost and not self._last_snapshot.connection_lost:
            self.log(
                f"Lost the connection to the hand ({snap.connection_lost}). It holds its last "
                "pose. Check the USB cable and the power supply, then connect again."
            )
        if snap.scene_frame is not self._last_snapshot.scene_frame or not snap.scene_on:
            self.scene_view.show_frame(snap.scene_frame if snap.scene_on else None)
        if self.session.episode_ended:
            self.log(f"Recording stopped: {self.session.episode_ended}")
            self.session.episode_ended = ""
            self._count_episodes()
        if self.session.policy_ended:
            self.log(f"Policy stopped: {self.session.policy_ended}. The hand opened.")
            if self.session.policy_log:
                self.log("Last output of the policy:")
            for line in self.session.policy_log:
                self.log(f"  {line[-160:]}")
            self.session.policy_ended = ""
            self._count_trials()
        if snap.recording_error and not self._last_snapshot.recording_error:
            self.log(f"Recording error: {snap.recording_error}")
        was_logging = self._last_snapshot.logging_to
        if snap.logging_to != was_logging:
            if was_logging:
                self.log(f"Saved the log to {was_logging}")
            if snap.logging_to:
                self.log(f"Logging to {snap.logging_to}")
        self._last_snapshot = snap
        self.bars.update_values(snap)
        if self.twin_view is not None:
            self.twin_view.show_angles(snap.actual)
        self._update_plot(snap)
        self._update_controls(snap)

    def _update_plot(self, snap: Snapshot) -> None:
        i = self.plot_finger.currentIndex()
        now = time.monotonic()
        target = snap.target[i] if snap.target is not None else np.nan
        self.history.append((now, target, snap.actual[i], snap.predicted[i]))
        while self.history and now - self.history[0][0] > HISTORY_S:
            self.history.popleft()
        data = np.array(self.history)
        t = data[:, 0] - now
        self.curve_target.setData(t, data[:, 1], connect="finite")
        self.curve_actual.setData(t, data[:, 2], connect="finite")
        self.curve_predicted.setData(t, data[:, 3], connect="finite")

    def _update_controls(self, snap: Snapshot) -> None:
        connected, busy = snap.connected, bool(snap.busy)
        if connected:
            source = "hand"
            if snap.mock:
                source = "simulated hand (MuJoCo twin)" if snap.twin else "simulated hand"
            self.hand_status.setText(f"{_dot('#50dc64')} Connected to {source}")
        elif snap.connection_lost:
            self.hand_status.setText(f"{_dot('#e65046')} Connection lost: connect again")
        else:
            self.hand_status.setText(f"{_dot(MUTED)} Not connected")
        self.connect_btn.setText("Disconnect" if connected else "Connect")
        self.port_combo.setEnabled(not connected and not self.mock_check.isChecked())
        self.mock_check.setEnabled(not connected)

        self.camera_btn.setText("Stop camera" if snap.camera_on else "Start camera")
        self.camera_combo.setEnabled(not snap.camera_on)
        if not snap.camera_on:
            self.camera_status.setText(f"{_dot(MUTED)} Camera off")
        elif snap.hand_detected:
            self.camera_status.setText(
                f"{_dot('#50dc64')} {snap.handedness} hand tracked · {snap.fps:.0f} fps"
            )
        else:
            self.camera_status.setText(f"{_dot('#ffaa00')} No hand in view · {snap.fps:.0f} fps")

        phase_text = {
            "thumb": "placing thumb (index held open)",
            "close": "thumb in place, index closing",
        }.get(snap.pinch_phase, "not pinching")
        gap = "–" if np.isnan(snap.pinch_gap) else f"{snap.pinch_gap:.2f}"
        enter = self.session.pinch.config.enter_gap
        self.pinch_status.setText(f"Pinch: {phase_text} · tip gap {gap} (pinch below {enter:.2f})")

        def names(mask: np.ndarray) -> str:
            return ", ".join(FINGER_LABELS[i].replace("\n", " ") for i in np.flatnonzero(mask))

        if snap.grasping:
            text = f"{_dot('#50dc64')} Holding an object"
        elif snap.contact.any():
            text = f"{_dot('#ffaa00')} Contact: {names(snap.contact)}"
        else:
            text = f"{_dot(MUTED)} No contact"
        if snap.held.any():
            text += f"<br>Gentle grip stopped: {names(snap.held)}"
        self.grasp_status.setText(text)

        if np.isnan(snap.predicted).all():
            text = f"{_dot(MUTED)} Prediction starts with teleoperation"
        elif snap.lagging.any():
            text = (
                f"{_dot('#e65046')} Behind the prediction: {names(snap.lagging)} "
                "(an object or another finger in the way)"
            )
        else:
            text = f"{_dot('#5ab4ff')} Following the prediction ({snap.shadow_model})"
        self.lag_status.setText(text)

        for btn in (self.test_btn, self.step_btn, self.open_btn):
            btn.setEnabled(connected and not busy)

        self._update_calibration_flow(snap)
        can_teleop = (
            connected and snap.camera_on and not busy and not self.flow.active and not snap.policy
        )
        self.teleop_btn.setEnabled(can_teleop)
        style = "font-size:15px; font-weight:bold;"
        if busy:
            self.teleop_btn.setText(f"Busy: {snap.busy}…")
        elif snap.policy:
            self.teleop_btn.setText("The policy drives the hand (step 8)")
        elif snap.teleop_on:
            self.teleop_btn.setText("⏸  Pause teleoperation")
            style += "background:#b3412f;"
        elif can_teleop:
            self.teleop_btn.setText("▶  Start teleoperation")
            style += "background:#2e7d46;"
        else:
            self.teleop_btn.setText("Connect hand and camera first")
        self.teleop_btn.setStyleSheet(style)

        if self._latency_end:
            left = self._latency_end - time.monotonic()
            if left <= 0 or not snap.teleop_on:
                self._finish_latency_benchmark()
            else:
                self.latency_btn.setText(f"Open and close your hand… {left:.0f} s")
        self.latency_btn.setEnabled(snap.teleop_on and not self._latency_end)

        self._update_recording(snap)
        self._update_training()
        self._update_rl()
        self._update_policy(snap)

        def fmt(v: float) -> str:
            return "   –" if np.isnan(v) else f"{v:5.1f}"

        self.stats.setText(
            f"modbus write    {fmt(snap.write_ms)} ms\n"
            f"camera → hand   {fmt(snap.pipeline_ms)} ms\n"
            f"bus errors      {snap.bus_errors}"
            + (f"\nlast error: {snap.last_error[:40]}" if snap.last_error else "")
        )

    def _update_recording(self, snap: Snapshot) -> None:
        recording = bool(snap.recording)
        self.scene_btn.setText("Stop scene camera" if snap.scene_on else "Start scene camera")
        self.scene_combo.setEnabled(not snap.scene_on)
        self.task_edit.setEnabled(not recording)
        has_task = bool(self.task_edit.text().strip())
        self.record_btn.setEnabled(snap.scene_on and snap.teleop_on and has_task and not recording)
        for b in (self.success_btn, self.failed_btn, self.discard_btn):
            b.setEnabled(recording)
        self.folder_btn.setEnabled(not recording)
        if recording:
            text = (
                f"{_dot('#e65046')} Recording {Path(snap.recording).name} · "
                f"{snap.episode_seconds:.1f} s · {snap.episode_frames} frames"
            )
        elif not snap.scene_on:
            text = f"{_dot(MUTED)} Start the scene camera"
        elif not snap.teleop_on:
            text = f"{_dot(MUTED)} Start teleoperation to record"
        elif not has_task:
            text = f"{_dot(MUTED)} Describe the task first"
        else:
            text = f"{_dot('#50dc64')} Ready to record"
        self.record_status.setText(text)

    def closeEvent(self, event) -> None:
        self.timer.stop()
        if self.train_proc is not None:
            self._train_stopping = True
        for proc in (self.train_proc, self.rl_proc, self.rl_watch_proc):
            if proc is not None:
                stop_tree(proc.processId())
                if not proc.waitForFinished(3000):
                    proc.kill()
        self.session.close()
        if self.twin_view is not None:
            self.twin_view.close_renderer()
        super().closeEvent(event)


def _dark_palette(app: QApplication) -> None:
    app.setStyle("Fusion")
    palette = QPalette()
    for role, color in {
        QPalette.ColorRole.Window: "#1e1f22",
        QPalette.ColorRole.WindowText: "#e8e8e8",
        QPalette.ColorRole.Base: "#151515",
        QPalette.ColorRole.AlternateBase: "#2a2b2e",
        QPalette.ColorRole.Text: "#e8e8e8",
        QPalette.ColorRole.Button: "#2c2e33",
        QPalette.ColorRole.ButtonText: "#e8e8e8",
        QPalette.ColorRole.Highlight: "#ffaa00",
        QPalette.ColorRole.HighlightedText: "#000000",
        QPalette.ColorRole.ToolTipBase: "#2c2e33",
        QPalette.ColorRole.ToolTipText: "#e8e8e8",
    }.items():
        palette.setColor(role, QColor(color))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor("#666"))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor("#666"))
    app.setPalette(palette)
    app.setStyleSheet(
        "QGroupBox { font-weight: bold; border: 1px solid #3a3c42; border-radius: 6px;"
        " margin-top: 10px; padding: 10px 8px 8px 8px; }"
        "QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #ffaa00; }"
        "QPushButton { padding: 6px 10px; border-radius: 4px; background: #2c2e33;"
        " border: 1px solid #4a4d55; }"
        "QPushButton:hover { background: #363940; border-color: #ffaa00; }"
        "QPushButton:disabled { color: #666; border-color: #33353a; background: #25262a; }"
    )


ICON_PATH = Path(__file__).parent / "assets" / "icon.svg"
CRASH_LOG = Path.home() / ".cache" / "inspire-hand-teleop" / "app.log"


def _report_unhandled(exc_type, exc, tb) -> None:
    """Without a terminal (desktop launcher) uncaught errors would vanish; log and show them."""
    text = "".join(traceback.format_exception(exc_type, exc, tb))
    CRASH_LOG.parent.mkdir(parents=True, exist_ok=True)
    with CRASH_LOG.open("a") as f:
        f.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')}\n{text}\n")
    if sys.__stderr__ is not None:
        sys.__stderr__.write(text)
    QMessageBox.critical(None, "Inspire Hand Teleop", f"{exc}\n\nDetails in {CRASH_LOG}")


def run_app(calibration_path: Path, camera_index: int | None = None) -> None:
    QApplication.setApplicationName("inspire-hand-teleop")
    QApplication.setDesktopFileName("inspire-hand-teleop")
    existing = QApplication.instance()
    app = existing if isinstance(existing, QApplication) else QApplication(sys.argv)
    app.setWindowIcon(QIcon(str(ICON_PATH)))
    sys.excepthook = _report_unhandled
    _dark_palette(app)
    window = MainWindow(calibration_path, camera_index)
    window.show()
    app.exec()
