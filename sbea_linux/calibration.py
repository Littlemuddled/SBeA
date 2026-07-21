"""严格加载并统一 SBeA MATLAB 与 OpenCV YAML 多相机标定。

内部统一保存按配置相机顺序排列的 ``C×3×4`` 投影矩阵；OpenCV格式还保留内参、
旋转、平移和畸变系数。所有形状和有限性在三角化前验证，禁止用缺失标定静默回退。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from scipy.io import loadmat


def _matrix(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    if isinstance(value, dict) and {"rows", "cols", "data"} <= set(value):
        value = np.asarray(value["data"], dtype=float).reshape(
            int(value["rows"]), int(value["cols"])
        )
    result = np.asarray(value, dtype=float)
    if result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {result.shape}")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains non-finite values")
    return result


class _OpenCVLoader(yaml.SafeLoader):
    pass


def _opencv_matrix(loader: yaml.Loader, node: yaml.Node) -> dict[str, Any]:
    return loader.construct_mapping(node, deep=True)


_OpenCVLoader.add_constructor("tag:yaml.org,2002:opencv-matrix", _opencv_matrix)


@dataclass(frozen=True)
class MultiCameraCalibration:
    projection: np.ndarray
    source_format: str
    use_distortion: bool
    intrinsics: np.ndarray | None = None
    rotations: np.ndarray | None = None
    translations: np.ndarray | None = None
    distortion: tuple[np.ndarray, ...] | None = None

    @property
    def camera_count(self) -> int:
        return int(self.projection.shape[0])

    def undistort_observations(self, points: np.ndarray) -> np.ndarray:
        """对每路像素观测去畸变，返回仍处于像素坐标系的线性三角化输入。"""
        result = np.asarray(points, dtype=float).copy()
        if not self.use_distortion:
            return result
        if self.intrinsics is None or self.distortion is None:
            raise RuntimeError("Distortion correction requested without OpenCV intrinsics")
        if result.shape[0] != self.camera_count or result.shape[-1] != 2:
            raise ValueError(f"Unexpected multi-camera point shape: {result.shape}")
        for camera in range(self.camera_count):
            original_shape = result[camera].shape
            flat = result[camera].reshape(-1, 1, 2)
            corrected = cv2.undistortPoints(
                flat,
                self.intrinsics[camera],
                self.distortion[camera],
                P=self.intrinsics[camera],
            )
            result[camera] = corrected.reshape(original_shape)
        return result

    def project_point(self, point: np.ndarray, camera: int) -> np.ndarray:
        """把单个世界三维点投影到指定配置相机，输出二维像素坐标。"""
        if self.use_distortion:
            if (
                self.intrinsics is None
                or self.rotations is None
                or self.translations is None
                or self.distortion is None
            ):
                raise RuntimeError("Distorted projection requested without OpenCV calibration")
            rotation_vector, _ = cv2.Rodrigues(self.rotations[camera])
            projected, _ = cv2.projectPoints(
                np.asarray(point, dtype=float).reshape(1, 3),
                rotation_vector,
                self.translations[camera],
                self.intrinsics[camera],
                self.distortion[camera],
            )
            return projected.reshape(2)
        homogeneous = self.projection[camera] @ np.r_[point, 1.0]
        if abs(homogeneous[2]) < 1e-12:
            raise RuntimeError("Projection has a degenerate homogeneous coordinate")
        return homogeneous[:2] / homogeneous[2]


def _load_opencv_yaml(path: Path, use_distortion: bool) -> MultiCameraCalibration:
    text = path.read_text(encoding="utf-8")
    if text.startswith("%YAML:1.0"):
        text = "\n".join(text.splitlines()[1:])
    payload = yaml.load(text, Loader=_OpenCVLoader)
    if not isinstance(payload, dict) or not isinstance(payload.get("cameras"), list):
        raise ValueError("OpenCV YAML must contain a cameras list in calibration-index order")
    cameras = payload["cameras"]
    if len(cameras) < 2:
        raise ValueError("OpenCV YAML requires at least two cameras")
    intrinsics = []
    rotations = []
    translations = []
    distortion: list[np.ndarray] = []
    for index, camera in enumerate(cameras):
        if not isinstance(camera, dict):
            raise ValueError(f"cameras[{index}] must be a mapping")
        intrinsics.append(_matrix(camera.get("K"), (3, 3), f"cameras[{index}].K"))
        rotations.append(_matrix(camera.get("R"), (3, 3), f"cameras[{index}].R"))
        translation = np.asarray(camera.get("t"), dtype=float).reshape(-1)
        if translation.shape != (3,) or not np.isfinite(translation).all():
            raise ValueError(f"cameras[{index}].t must contain three finite values")
        translations.append(translation)
        coefficients = np.asarray(camera.get("dist_coeffs", []), dtype=float).reshape(-1)
        if use_distortion and coefficients.size == 0:
            raise ValueError(
                f"cameras[{index}].dist_coeffs is required when use_distortion is true"
            )
        if not np.isfinite(coefficients).all():
            raise ValueError(f"cameras[{index}].dist_coeffs contains non-finite values")
        distortion.append(coefficients)
    k = np.stack(intrinsics)
    r = np.stack(rotations)
    t = np.stack(translations)
    projection = np.stack([k[i] @ np.c_[r[i], t[i]] for i in range(len(cameras))])
    return MultiCameraCalibration(
        projection=projection,
        source_format="opencv_yaml",
        use_distortion=use_distortion,
        intrinsics=k,
        rotations=r,
        translations=t,
        distortion=tuple(distortion),
    )


def load_calibration(
    path: Path,
    source_format: str,
    camera_order: list[int],
    use_distortion: bool = False,
) -> MultiCameraCalibration:
    """加载标定并按YAML中视频相机的``calibration_index``顺序重排。"""
    if source_format == "matlab_sbea":
        if use_distortion:
            raise ValueError("matlab_sbea loader has no released distortion coefficients")
        payload = loadmat(path, squeeze_me=True, struct_as_record=False)
        if "caliParams" not in payload:
            raise ValueError(f"MATLAB calibration lacks caliParams: {path}")
        raw = np.asarray(payload["caliParams"].cam_mat_all, dtype=float)
        if raw.ndim != 3 or raw.shape[:2] != (3, 4):
            raise ValueError(f"Unexpected SBeA projection matrix shape: {raw.shape}")
        calibration = MultiCameraCalibration(
            projection=raw.transpose(2, 0, 1),
            source_format=source_format,
            use_distortion=False,
        )
    elif source_format == "opencv_yaml":
        calibration = _load_opencv_yaml(path, use_distortion=use_distortion)
    else:
        raise ValueError(f"Unsupported calibration format: {source_format}")

    if len(camera_order) < 2 or len(set(camera_order)) != len(camera_order):
        raise ValueError(f"Camera order must contain at least two unique indices: {camera_order}")
    if min(camera_order) < 0 or max(camera_order) >= calibration.camera_count:
        raise ValueError(
            f"Camera order {camera_order} outside calibration with {calibration.camera_count} cameras"
        )
    order = np.asarray(camera_order, dtype=int)
    return MultiCameraCalibration(
        projection=calibration.projection[order],
        source_format=calibration.source_format,
        use_distortion=calibration.use_distortion,
        intrinsics=None if calibration.intrinsics is None else calibration.intrinsics[order],
        rotations=None if calibration.rotations is None else calibration.rotations[order],
        translations=None if calibration.translations is None else calibration.translations[order],
        distortion=None
        if calibration.distortion is None
        else tuple(calibration.distortion[index] for index in order),
    )
