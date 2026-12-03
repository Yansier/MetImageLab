# Phase 1A 环境记录

采集日期：2026-12-03（Asia/Shanghai）

## 系统与硬件

| 项目 | 实测值 |
|---|---|
| 系统 | 注册表 `Windows 10 Pro`，DisplayVersion 25H2，Build 26200.9974，x64 |
| CPU | 11th Gen Intel Core i5-11300H @ 3.10GHz，4 核 / 8 线程 |
| 内存 | 总计 15.79 GiB；采集时可用 2.31 GiB |
| GPU | NVIDIA GeForce MX450，2,048 MiB，Compute Capability 7.5 |
| NVIDIA 驱动 | 517.47 |
| `nvidia-smi` CUDA 字段 | 11.7（驱动支持上限，不代表 CUDA Toolkit 已安装） |
| CUDA Toolkit | `nvcc` 不在 PATH，未检测到独立 Toolkit |
| D 盘可用空间 | 安装和产物完成后 235.06 GiB |

受当前执行权限限制，`Get-CimInstance` 与 `systeminfo` 未能返回完整信息；系统版本来自注册表和 .NET，CPU/内存来自注册表、Python `platform` 与 `psutil`，GPU 来自 `nvidia-smi`。没有据显卡名称推断 CUDA 可用性。

## Python 与推理环境

| 项目 | 实测值 |
|---|---|
| 初始全局 Python | `py -0p`：无已安装 Python；WindowsApps 占位程序不可用 |
| 项目 Python | 3.11.9 x64，安装于 `.python311` |
| 虚拟环境 | `.venv`，`venv` 与 pip 实测可用 |
| Python 可执行文件 | `.\.venv\Scripts\python.exe`（相对于项目目录） |
| PyTorch | 2.0.1+cu117 |
| `torch.version.cuda` | 11.7 |
| `torch.cuda.is_available()` | `True`（实际创建 CUDA 张量成功） |
| CUDA 设备 | `cuda:0`，NVIDIA GeForce MX450 |
| ONNX Runtime | 1.20.1；可用 provider 为 Azure、CPU；RapidOCR 配置使用 CPU |
| OpenCV | 4.11.0 |
| Pillow | 10.4.0 |
| NumPy | 1.26.4 |
| RapidOCR ONNX Runtime | 1.4.4 |
| LaMa 调用方式 | 项目内轻量预处理 + `torch.jit.load`；不依赖封装包 |

LaMa 最终轻量实现已在 GPU 上成功实测：模型加载 3.0089 秒，输入 222×296 时程序按模型需要把宽度补齐到 224，再裁回 222×296，并强制以原图像素进行遮罩合成。批处理中 PyTorch 报告单图峰值已分配显存 231.3 MiB；进程 RSS 峰值约 2,641.0 MiB。CPU/GPU 利用率百分比未持续采样，标记为未测量。

## 模型与哈希

| 文件 | 来源 | SHA-256 |
|---|---|---|
| `models/big-lama.pt` | simple-lama-inpainting v0.1.0 GitHub Release | `7BA7AA7AC37A4D41FDBBEBA3A2AF7EAD18058552997E3A3CD1A3B2210C9E6B4C` |
| `ch_PP-OCRv4_det_infer.onnx` | rapidocr-onnxruntime 1.4.4 包内模型 | `D2A7720D45A54257208B1E13E36A8479894CB74155A5EFE29462512D42F49DA9` |
| `ch_PP-OCRv4_rec_infer.onnx` | rapidocr-onnxruntime 1.4.4 包内模型（本阶段未调用识别） | `48FC40F24F6D2A207A2B1091D3437EB3CC3EB6B676DC3EF9C37384005483683B` |
| `ch_ppocr_mobile_v2.0_cls_infer.onnx` | rapidocr-onnxruntime 1.4.4 包内模型（本阶段未调用方向分类） | `E47ACEDF663230F8863FF1AB0E64DD2D82B838FCEB5957146DAB185A89D6215C` |

RapidOCR 包声明 Apache-2.0；作为模型来源参考的 simple-lama-inpainting 仓库/安装包 LICENSE 为 Apache-2.0；PyTorch 为 BSD-3-Clause；ONNX Runtime 为 MIT；OpenCV Python 包为 Apache-2.0。最终程序不依赖 simple-lama-inpainting 包。`big-lama.pt` 的 Release 页面没有在下载文件旁单独声明权重的商业使用条款，因此不能把封装代码许可证自动等同于权重许可证；进入商业批量使用前需单独确认权重授权。
