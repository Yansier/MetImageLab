# MetImageLab Phase 1A

本目录是游戏封面文字检测、自动遮罩及局部修复的小样本技术验证。程序只接受最多 20 张项目内样本，避免误把原素材目录当成全量批处理输入。

## Phase 1A 阶段审查

GitHub 提供代码、测试与脱敏报告。测试样本、模型和视觉材料保存在本地，视觉材料的入口见本地验收包根目录的 `REVIEW_INDEX.md`。

- [Phase 1A.1 跨素材验证](reports/review_public/phase1a1/phase1a1-report.md)
- [Phase 1A.2 PP 独立验证](reports/review_public/phase1a2/phase1a2-report.md)
- [Phase 1A.3 英文标题与无损 WebP](reports/review_public/phase1a3/phase1a3-report.md)
- [同步前自动化测试](reports/review_public/automation-tests.md)

在已配置英文和中文素材目录的本地环境，可用 `phase1a3.py diagnostic` 运行小样本英文诊断。独立验证读取已冻结的 PP 配置，运行 `phase1a3.py independent` 后可用 `phase1a3.py verify` 复核。各命令写入独立阶段目录并拒绝覆盖已有产物。

## Phase 1A.1 本地实验

新版 CLI 的默认输出是 `outputs/phase1a1/PP_ZH` 与 `reports/phase1a1/PP_ZH`。下方 Phase 1A 命令是历史记录。

```powershell
.\.venv\Scripts\python.exe .\phase1a.py --input .\samples --output .\outputs\phase1a1\PP_ZH --report-dir .\reports\phase1a1\PP_ZH --engine hybrid --mask-mode light --dilation 2
.\.venv\Scripts\python.exe .\experiment_phase1a1.py cross
.\.venv\Scripts\python.exe .\experiment_phase1a1.py compare
.\.venv\Scripts\python.exe .\experiment_phase1a1.py verify
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

`cross` 使用已准备的四组本地副本并分组生成结果。若需复现采样，在原始素材目录可用且实验目标为空时，依次运行 `inventory_phase1a1.py` 和 `experiment_phase1a1.py prepare`。原始素材只读。请按顺序执行各组，避免多个模型进程争用内存。已有文件默认拒绝覆盖。

## 已验证环境

- Windows x64，Python 3.11.9 独立环境
- RapidOCR ONNX Runtime 1.4.4（OCR 在 CPU 上运行）
- PyTorch 2.0.1 + CUDA 11.7，直接加载 LaMa TorchScript 权重
- NVIDIA GeForce MX450 2GB；本机 `torch.cuda.is_available()` 实测为 `True`
- OpenCV 4.11.0、Pillow 10.4.0、NumPy 1.26.4

完整环境记录见 [reports/environment.md](reports/environment.md)，实测结论见 [reports/phase1a-report.md](reports/phase1a-report.md)。

## 环境安装

若机器已有兼容的 Python 3.11：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
```

本次机器原先没有可用 Python，因此从 Python 官网安装程序把 Python 3.11.9 安装到项目内 `.python311`，没有修改全局 PATH、文件关联或系统 Python：

```powershell
curl.exe -L https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe -o python-3.11.9-amd64.exe
# 以安静模式安装到 .python311；随后：
.\.python311\python.exe -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
```

下载 LaMa TorchScript 权重：

```powershell
New-Item -ItemType Directory -Force .\models | Out-Null
curl.exe -L https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt -o .\models\big-lama.pt
Get-FileHash -Algorithm SHA256 .\models\big-lama.pt
```

预期 SHA-256：`7BA7AA7AC37A4D41FDBBEBA3A2AF7EAD18058552997E3A3CD1A3B2210C9E6B4C`。

模型和依赖下载完成后，OCR 与 LaMa 推理无需联网。RapidOCR 的检测模型随 Python 包安装，LaMa 使用项目内 `models/big-lama.pt`。

## 样本准备

本次从 619 张 WebP 中等距检查 72 个候选，再按图像复杂度自动分层选择 18 张。运行时，将示例中的源目录替换为本机素材路径。

```powershell
.\.venv\Scripts\python.exe .\prepare_samples.py `
  --source "<本机素材目录>" `
  --destination .\samples `
  --report-dir .\reports `
  --count 18 `
  --candidate-count 72
```

脚本将样本清单、源路径与复制前 SHA-256 写入本机的 `reports/sample_manifest.csv`。目标文字说明不参与遮罩输入。GitHub 仓库提供代码和文字报告，样本图片、模型权重及视觉产物由本机保存。

## 实际运行命令

```powershell
.\.venv\Scripts\python.exe .\phase1a.py `
  --input .\samples `
  --output .\outputs `
  --report-dir .\reports `
  --engine both `
  --baseline-count 6 `
  --device auto `
  --mask-mode foreground
```

程序执行以下规则：

- 2 倍放大后以 RapidOCR 做纯检测，再把坐标映射回原尺寸。
- 只选择图像中下部 45% 内、且不落入最底部 11% 页脚的候选；页脚厂商标识保留并记录。
- 在 OCR 多边形内自动提取浅色字形，膨胀 2 像素覆盖描边；必要时可用 `--mask-mode polygon` 做诊断对照。
- LaMa TorchScript 只初始化一次；`both` 仅对前 6 张额外生成 OpenCV Telea 对照。`simple-lama-inpainting 0.1.2` 曾被实际评估，但其依赖元数据与本机可用的 PyTorch/Pillow 组合冲突，最终改用等价的项目内轻量预处理和 `torch.jit.load`。
- 最终图像由原图与最终遮罩逐像素合成。遮罩外像素直接取自原图，Alpha 通道保持不变。
- 默认拒绝覆盖已有输出；只有显式传入 `--overwrite` 才会替换 Phase 1A 产物。
- 单张异常会写入 CSV 并继续处理后续样本。

独立复核：

```powershell
.\.venv\Scripts\python.exe .\verify_run.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 产物

- `samples/`：18 张哈希校验后的真实样本副本
- `outputs/masks/`：实际传入修复模型的二值遮罩
- `outputs/overlays/`：检测区域、目标带与页脚保护线预览
- `outputs/results/`：最终无损 PNG
- `outputs/comparisons/`：逐张对比图与总览联系表
- `outputs/baselines/`：6 张 OpenCV Telea 对照
- `reports/results.csv`：逐图检测、遮罩、耗时与强制校验记录
- `reports/integrity_check.json`：独立源哈希与像素一致性复核
- `reports/visual_review.csv`：Codex 初步视觉分级，不能替代负责人验收

当前结果未达到 80% 直接可用参考线，不能开始全量处理。详见执行报告。
