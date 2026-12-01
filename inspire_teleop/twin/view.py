"""Offscreen 3D rendering of the hand model posed from angles, for the app's twin view."""

from __future__ import annotations

import importlib
import os
from typing import Any

import numpy as np
import numpy.typing as npt

from .mujoco_twin import load_model, set_pose

# offscreen rendering without a window; only takes effect before the first `import mujoco`
os.environ.setdefault("MUJOCO_GL", "egl")


class TwinRenderer:
    """Renders the right RH56 at given angles (hand units) from an orbiting camera."""

    def __init__(self, width: int = 480, height: int = 480) -> None:
        mujoco: Any = importlib.import_module("mujoco")
        self._mujoco = mujoco
        self.model = load_model()
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height, width)
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = [0.01, 0.0, 0.17]
        self.camera.distance, self.camera.azimuth, self.camera.elevation = 0.24, 150.0, -15.0

    def render(self, angles: npt.ArrayLike) -> np.ndarray:
        """RGB image (height x width x 3, uint8) of the hand at `angles` (NaN = open)."""
        set_pose(self.model, self.data, angles)
        self.renderer.update_scene(self.data, self.camera)
        return self.renderer.render()

    def orbit(self, dx: float, dy: float) -> None:
        """Rotate the camera by a mouse drag of (dx, dy) pixels."""
        self.camera.azimuth -= 0.4 * dx
        self.camera.elevation = float(np.clip(self.camera.elevation - 0.4 * dy, -89.0, 89.0))

    def zoom(self, steps: float) -> None:
        """Move the camera closer (positive steps) or further away."""
        self.camera.distance = float(np.clip(self.camera.distance * 0.9**steps, 0.12, 1.0))

    def close(self) -> None:
        self.renderer.close()
