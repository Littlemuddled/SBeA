"""编译 VisTR 使用的可变形卷积 CUDA 扩展。

所有源码路径都相对本文件解析，因此可以直接在项目根目录执行本脚本，不依赖
调用者当前所在目录。
"""

from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


HERE = Path(__file__).resolve().parent
SOURCE_ROOT = HERE / "deformable"


setup(
    name="sbea-vistr-deform-conv",
    ext_modules=[
        CUDAExtension(
            "sbea.models.vistr.models.dcn._C",
            [
                str(SOURCE_ROOT / "deform_conv.cpp"),
                str(SOURCE_ROOT / "deform_conv_cuda.cu"),
                str(SOURCE_ROOT / "deform_conv_cuda_kernel.cu"),
            ],
            include_dirs=[str(SOURCE_ROOT)],
            define_macros=[("WITH_CUDA", None)],
            extra_compile_args={
                "nvcc": [
                    "-O3",
                    "-DCUDA_HAS_FP16=1",
                    "-D__CUDA_NO_HALF_OPERATORS__",
                    "-D__CUDA_NO_HALF_CONVERSIONS__",
                    "-D__CUDA_NO_HALF2_OPERATORS__",
                ],
                "cxx": ["-O3"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
