"""直接从 DeepLabCut TensorFlow checkpoint 推理单鼠 crop。

公开 SBeA checkpoint 保存的是 TensorFlow 1.x 图。这里沿用图中的热图和局部偏移输出，
不替换姿态模型，也不调用无法审计的空结果回退。输入图解码、张量名、GPU和速度都会写入
调用方的摘要。
"""

from __future__ import annotations

import time
import ctypes
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np


def configure_tensorflow_cuda() -> dict[str, Any]:
    """预加载 conda CUDA 11.x/cuDNN，返回可审计的动态库状态。

    服务器系统默认 CUDA 13 与发布版 TensorFlow 2.10 的 CUDA 11 ABI 不同。
    仅在 Python 进程内修改 ``LD_LIBRARY_PATH`` 对已经启动的动态加载器不可靠，
    因此这里同时用绝对路径预加载关键库；TensorFlow 导入后即可复用这些句柄。
    """

    library_dirs = [
        Path(sys.prefix) / "lib",
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
        / "torch"
        / "lib",
    ]
    existing = os.environ.get("LD_LIBRARY_PATH")
    values = [str(path) for path in library_dirs if path.is_dir()]
    if existing:
        values.append(existing)
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(values)
    names = [
        "libcudart.so.11.0",
        "libcublas.so.11",
        "libcublasLt.so.11",
        "libcufft.so.10",
        "libcurand.so.10",
        "libcusolver.so.11",
        "libcusparse.so.11",
        "libcudnn.so.8",
    ]
    preloaded: dict[str, str] = {}
    for name in names:
        candidates = [directory / name for directory in library_dirs]
        candidate = next((item for item in candidates if item.is_file()), None)
        if candidate is None:
            preloaded[name] = "missing"
            continue
        try:
            ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
            preloaded[name] = str(candidate)
        except OSError as error:
            preloaded[name] = f"load_error:{error}"
    return {"ld_library_path": os.environ["LD_LIBRARY_PATH"], "preloaded": preloaded}


def decode_dlc_predictions(
    part_logits: np.ndarray,
    locref: np.ndarray,
    crop_boxes: np.ndarray,
    crop_size: int,
    locref_stdev: float,
    keypoint_count: int,
) -> np.ndarray:
    """把 DLC 热图和 location refinement 解码回原 crop 坐标。"""

    part_logits = np.asarray(part_logits)
    locref = np.asarray(locref)
    crop_boxes = np.asarray(crop_boxes)
    if part_logits.ndim != 4 or locref.ndim != 4:
        raise ValueError("DLC logits and locref must both be four-dimensional")
    if part_logits.shape[:3] != locref.shape[:3]:
        raise ValueError("DLC logits and locref spatial shapes differ")
    if part_logits.shape[-1] != keypoint_count:
        raise RuntimeError(
            f"Configured {keypoint_count} keypoints, model returned {part_logits.shape}"
        )
    if locref.shape[-1] != keypoint_count * 2:
        raise RuntimeError(f"Location refinement shape is invalid: {locref.shape}")
    if crop_boxes.shape != (part_logits.shape[0], 4):
        raise ValueError("crop_boxes must have shape (batch, 4)")
    if crop_size < 1 or locref_stdev <= 0:
        raise ValueError("crop_size and locref_stdev must be positive")

    heatmaps = 1.0 / (1.0 + np.exp(-part_logits))
    offsets = locref.reshape(*locref.shape[:3], -1, 2) * locref_stdev
    stride_y = crop_size / heatmaps.shape[1]
    stride_x = crop_size / heatmaps.shape[2]
    output = np.empty((heatmaps.shape[0], keypoint_count, 3), dtype=np.float32)
    for sample in range(heatmaps.shape[0]):
        x1, y1, x2, y2 = crop_boxes[sample]
        crop_width = x2 - x1
        crop_height = y2 - y1
        if crop_width <= 0 or crop_height <= 0:
            raise ValueError(f"Degenerate crop box: {crop_boxes[sample].tolist()}")
        for keypoint in range(keypoint_count):
            flat_index = int(np.argmax(heatmaps[sample, :, :, keypoint]))
            grid_y, grid_x = np.unravel_index(flat_index, heatmaps.shape[1:3])
            offset_x, offset_y = offsets[sample, grid_y, grid_x, keypoint]
            network_x = (grid_x + 0.5) * stride_x + float(offset_x)
            network_y = (grid_y + 0.5) * stride_y + float(offset_y)
            output[sample, keypoint] = (
                x1 + network_x / crop_size * crop_width,
                y1 + network_y / crop_size * crop_height,
                heatmaps[sample, grid_y, grid_x, keypoint],
            )
    if not np.isfinite(output).all():
        raise RuntimeError("Decoded DLC predictions contain non-finite values")
    return output


def _checkpoint_files(prefix: Path) -> list[Path]:
    """验证 TensorFlow checkpoint 的图、索引和数据分片均存在。"""

    required = [Path(str(prefix) + ".meta"), Path(str(prefix) + ".index")]
    missing = [path for path in required if not path.is_file()]
    data = sorted(prefix.parent.glob(prefix.name + ".data-*"))
    if missing or not data:
        raise FileNotFoundError(
            f"Incomplete TensorFlow checkpoint {prefix}; missing={missing}, data={data}"
        )
    return required + data


def predict_dlc_crop_images(
    *,
    checkpoint_prefix: Path,
    image_paths: Sequence[Path],
    keypoint_count: int,
    crop_size: int = 320,
    locref_stdev: float = 7.2801,
    gpu: int = 0,
    input_tensor_name: str = "fifo_queue_Dequeue:0",
    part_logits_tensor_name: str = "pose/part_pred/block4/BiasAdd:0",
    locref_tensor_name: str = "pose/locref_pred/block4/BiasAdd:0",
) -> tuple[np.ndarray, dict[str, Any]]:
    """在指定 GPU 上逐张推理，返回 ``N×K×(x,y,score)`` 和运行元数据。

    发布图把输入 batch 固定为1，因此这里有意不做虚假的批量参数。逐张运行虽然吞吐较低，
    但与作者图完全兼容；所有图片必须成功解码，否则立即终止。
    """

    checkpoint_prefix = checkpoint_prefix.resolve()
    checkpoint_files = _checkpoint_files(checkpoint_prefix)
    paths = [Path(path).resolve() for path in image_paths]
    if not paths:
        raise ValueError("No DLC holdout images were supplied")
    if keypoint_count < 1:
        raise ValueError("keypoint_count must be positive")

    # 延迟导入，读取报告和运行纯CPU指标测试时不会初始化 TensorFlow。
    import tensorflow as tf

    tf.compat.v1.disable_eager_execution()
    gpus = tf.config.list_physical_devices("GPU")
    if gpu < 0 or gpu >= len(gpus):
        raise RuntimeError(f"Requested GPU {gpu}, available devices: {gpus}")
    graph = tf.Graph()
    with graph.as_default():
        saver = tf.compat.v1.train.import_meta_graph(
            str(checkpoint_prefix) + ".meta", clear_devices=True
        )
    try:
        input_tensor = graph.get_tensor_by_name(input_tensor_name)
        part_logits_tensor = graph.get_tensor_by_name(part_logits_tensor_name)
        locref_tensor = graph.get_tensor_by_name(locref_tensor_name)
    except KeyError as error:
        available = [operation.name for operation in graph.get_operations()]
        likely = [name for name in available if "part_pred" in name or "locref" in name]
        raise RuntimeError(
            f"DLC graph tensor missing: {error}; likely output operations={likely[-20:]}"
        ) from error

    config = tf.compat.v1.ConfigProto()
    config.gpu_options.allow_growth = True
    config.gpu_options.visible_device_list = str(gpu)
    predictions = np.empty((len(paths), keypoint_count, 3), dtype=np.float32)
    source_shapes = np.empty((len(paths), 2), dtype=np.int32)
    started = time.perf_counter()
    with tf.compat.v1.Session(graph=graph, config=config) as session:
        saver.restore(session, str(checkpoint_prefix))
        for index, image_path in enumerate(paths):
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Cannot decode DLC holdout image: {image_path}")
            height, width = image.shape[:2]
            source_shapes[index] = (height, width)
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            network_rgb = cv2.resize(
                rgb, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR
            ).astype(np.float32)
            part_logits, locref = session.run(
                [part_logits_tensor, locref_tensor],
                feed_dict={input_tensor: network_rgb[None]},
            )
            predictions[index] = decode_dlc_predictions(
                part_logits,
                locref,
                np.asarray([[0, 0, width, height]], dtype=np.float32),
                crop_size,
                locref_stdev,
                keypoint_count,
            )[0]
            if (index + 1) % 100 == 0 or index + 1 == len(paths):
                print(f"dlc_holdout_images={index + 1}/{len(paths)}", flush=True)
    elapsed = time.perf_counter() - started
    runtime = {
        "tensorflow_version": tf.__version__,
        "gpu_index": gpu,
        "gpu_devices": [device.name for device in gpus],
        "checkpoint_prefix": str(checkpoint_prefix),
        "checkpoint_files": [str(path) for path in checkpoint_files],
        "input_tensor": input_tensor.name,
        "part_logits_tensor": part_logits_tensor.name,
        "locref_tensor": locref_tensor.name,
        "image_count": len(paths),
        "source_image_shapes": np.unique(source_shapes, axis=0).tolist(),
        "elapsed_seconds": elapsed,
        "images_per_second": len(paths) / elapsed,
        "batch_size": 1,
        "crop_size": crop_size,
        "locref_stdev": locref_stdev,
    }
    return predictions, runtime
