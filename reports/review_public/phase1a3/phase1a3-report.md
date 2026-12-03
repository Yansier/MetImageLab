# MetImageLab Phase 1A.3 执行报告

英文 PP 的 20 张独立样本中，**20/20 个自动文件名与封面可见英文标题的标准化结果一致，13/20 张修复达到初步可直接使用条件，两项同时达标 13/20**。命名超过 18/20 参考线，修复低于 16/20。建议暂缓进入 Phase 1B 正式批处理，复核七张修复疑难图，并保留自动命名复核机制。视觉分级由负责人最终验收。

## 英文素材与抽样

英文实际目录及数量为 9GAME 71、CQ9 35、JDB 72、PG 165、PRAGMATICPLAY 619，共 962 张。皆为 WebP，全部可解码。PP 英文目录名为 PRAGMATICPLAY，中文对应 PP_ZH。962 个英文源文件名均与相应中文目录文件名匹配，但文件尺寸和具体图像版式有差异。英文标题多为上下两行粗体，嵌图艺术字和特色标签仍可出现在画面中。详见 [盘点及版本报告](inventory-report.md)。

先从五组各复制 4 张诊断图，覆盖单行、双行、颜色与艺术字共存、数字、撇号、人物覆盖及特色标签。实际独立标题多为白字，彩色文字主要是需要保留的嵌图艺术字。PG 纳入了目视确认的 `pg65.webp`。四张 PP 诊断图随后用同一参数做一次阴影补偿对照。独立验证使用种子 `2026120303`，从排除 PP 预览和诊断的 14 个名字后剩余的 605 个候选路径中随机取 20 张，去除与已看样本相同的 SHA-256。见 [诊断清单](diagnostic_manifest.json)、[独立抽样记录](independent_sampling.json) 和 [独立清单](independent_manifest.json)。

## OCR、命名与保护规则

沿用 RapidOCR 1.4.4 包内 PP-OCRv4 检测与识别模型，先定位再识别，用行中心分行并按从上到下、行内从左到右合并。默认目标区是图像高度 65% 至页脚保护线之间。结合位置、框高、居中程度、浅色字形比例和 OCR 文本筛选。报告保存原图坐标、每框文字和识别分数，命名框和修复框分别记录。命名使用标题框最低识别分数作为审核线索。

`PG/pg65.webp` 实际识别出两个标题块 `MAHJONG`、`WAYS`，合并为 `MAHJONG WAYS`。上方嵌图文字和下方 `PGSOFT` 被排除，生成 jhyl_PG_MAHJONGWAYS.webp（本地验收包 `outputs/phase1a3/diagnostic/results/PG/jhyl_PG_MAHJONGWAYS.webp`）。

标准化保留大写 A–Z 和数字，目录片段取实际英文子目录名。无法可靠提取标题、混排范围不明或路径不合法时使用待审核临时名。冲突按 Windows 大小写不敏感规则检测，追加源文件主体或用源文件哈希生成稳定后缀。原路径记录在映射表中，输出采用独占写入。

首轮有两个高分识别错误，`THOR 2 → TH0R2`（约 0.926）和 `888 GOLD → 888 G0LD`（约 0.980），均在目视复核中判为命名错误。后续规则对单词内部的疑似数字 0/1 混淆改用待审核临时名，保留识别原文。PP 对照已实测 `888 G0LD` 变为待审核，CQ9 同类情况由测试覆盖。规则没有替换任何字母或数字。

MEGAWAYS、X-HUGE 和 X-Lock 是在排版判定后的审批提示，而非全局禁用词。诊断中观察到完整的独立 `MEGAWAYS` 行、独立 `X-HUGE` 行和混排 `GUNNER X-LOCK` 行。这三行均保留原像素，文件名进入待审核，避免截断后冒充正式名称。独立 PP 组的 `SUPER SCATTER` 与 `SUGAR RUSH` 同字体同版式，按画面两行展示的完整标题记录。厂商页脚、版权小标与嵌图文字需要以现场版式和识别区域判断。

## 分组成绩与冻结 PP 结果

下面按封面可见标题对照标准文件名；存在特色标签歧义的样本单列。修复初审使用 222×296 原尺寸对比，检查残影、纹理、色块和结构，不采纳仍有明显异常的图片。

| 诊断组 | 样本 | 正确命名 | 命名错误 | 名称待确认 | 修复候选 | 两项均达标 |
|---|---:|---:|---:|---:|---:|---:|
| 9GAME | 4 | 4 | 0 | 0 | 2 | 2 |
| CQ9 | 4 | 3 | 1 | 0 | 0 | 0 |
| JDB | 4 | 2 | 0 | 2 | 0 | 0 |
| PG | 4 | 4 | 0 | 0 | 3 | 3 |
| PRAGMATICPLAY | 4 | 2 | 1 | 1 | 1 | 0 |
| 首轮诊断合计 | 20 | 15 | 2 | 3 | 6 | 5 |

首轮自动状态为 17 个待视觉核验的标准文件名、3 个临时名；高分错误包含在 17 个之中。9GAME 的主要难点是紫色或粉色渐变残影。CQ9 的英文标题可能紧贴保留的彩色艺术字，如 `NIGHT CITY` 的首行因保护冲突未清除干净。JDB 同时有艺术字重叠和特色标签边界问题。PG 托底较平滑的封面较好，人物衣襟和长阴影仍会出问题。诊断图和细节见 [逐图视觉分级](visual_review.csv)。

PP 诊断对照把 222 像素宽图的字形膨胀由 2 增至 3 像素，再向下补偿 3 像素阴影。BUSY BEES 和 GOLD PARTY 2 AFTER HOURS 的绿色底纹残影明显减轻，MEGAWAYS 行继续受保护。选定此统一配置后冻结，独立样本未用于参数调整。见 阴影对照（本地验收包 `outputs/phase1a3/shadow_trial/comparisons/PRAGMATICPLAY_222x296_01.png`） 与 [冻结配置](frozen_pp_profile.json)。

| PP 独立验证项 | 实测 | 参考线 |
|---|---:|---:|
| 处理并保存 | 20/20 | 20 张样本 |
| 识别及标准文件名正确 | 20/20 | 至少 18/20 |
| 修复可直接使用候选 | 13/20 | 至少 16/20 |
| 同时满足两项 | 13/20 | 单独统计 |
| 无损完整性通过 | 20/20 | 全部通过 |

七张修复疑难图包括橙色圆斑和前景突块、棉花糖与紫色区的可见色带、人物腹部结构幻变，以及低对比可见暗影。独立组二次 OCR 没有报出残留框，表明仅靠 OCR 复扫看不到这些视觉问题。独立命名准确性按封面文字规范化核对，未对照外部游戏目录。

## 无损 WebP、源素材与测试

Python 3.11.9、Pillow 10.4.0、libwebp 1.4.0、PyTorch 2.0.1+cu117、CUDA 11.7、MX450 和原 LaMa 权重继续使用。默认 WebP 使用 `lossless=True, exact=True`。先在内存中对编码结果逐像素核对，再原子发布并重新读取文件验证。PNG 为显式安全选项。

- 首轮诊断与独立验证合计 **40/40** 个无损 WebP 可重新解码，格式和宽高正确，遮罩外变化、保护区变化、Alpha 变化及遮罩与保护区相交像素均为 0。另 4 张对照图也通过写入时的像素复读。44 个文件均核对为无损 VP8L 编码。
- 40 个已处理英文源文件及复制样本与采样 SHA-256 一致。中英文源目录共 1,932 个文件复查的路径、大小、修改时间一致。未抽样素材采用元数据核查。
- 40 张正式测试图均为 RGB。RGBA 合成图验证了无损 WebP 对全透明像素的隐藏 RGB 与 Alpha 的原样保留，并验证 PNG 选项。既有 15 项和新增 9 项测试均通过，`pip check` 无冲突。
- 权重 SHA-256 与前阶段一致，`big-lama.pt` 商业使用授权仍待确认。

## 串行耗时

诊断、阴影对照、独立验证使用各自的串行进程。每次启动仅加载一份模型并在组内和组间复用。

| 运行 | 图数 | 逐图总耗时（秒） | 单图中位（秒） | OCR / LaMa 加载（秒） | 采样最大 RSS（MiB） |
|---|---:|---:|---:|---:|---:|
| 首轮诊断 | 20 | 39.22 | 1.226 | 0.269 / 2.632 | 2695.60 |
| PP 阴影对照 | 4 | 12.78 | 2.989 | 0.291 / 1.952 | 2841.33 |
| PP 独立验证 | 20 | 27.89 | 0.968 | 0.306 / 2.151 | 2843.94 |

独立验证包含 5 张联系表渲染的运行时间为 28.96 秒，逐图平均 1.394 秒。诊断和独立组 PyTorch 实测分配显存峰值均为 231.3 MiB。

## 交付路径

- [总文件名映射表（含两项目视分级）](filename_mapping.csv) · [诊断 OCR 与区域](diagnostic/ocr_regions.json) · [独立 OCR 与区域](independent/ocr_regions.json) · [独立完整性复核](integrity_check.json)。
- 诊断原图联系表（本地验收包 `outputs/phase1a3/diagnostic/originals`） · 独立原图联系表（本地验收包 `outputs/phase1a3/independent/originals`）。
- 诊断对比：9GAME（本地验收包 `outputs/phase1a3/diagnostic/comparisons/9GAME_222x296_01.png`） · CQ9（本地验收包 `outputs/phase1a3/diagnostic/comparisons/CQ9_222x296_01.png`） · JDB（本地验收包 `outputs/phase1a3/diagnostic/comparisons/JDB_222x296_01.png`） · PG（本地验收包 `outputs/phase1a3/diagnostic/comparisons/PG_222x296_01.png`） · PRAGMATICPLAY（本地验收包 `outputs/phase1a3/diagnostic/comparisons/PRAGMATICPLAY_222x296_01.png`）。
- PP 独立对比，每页 4 张：1（本地验收包 `outputs/phase1a3/independent/comparisons/PRAGMATICPLAY_222x296_01.png`） · 2（本地验收包 `outputs/phase1a3/independent/comparisons/PRAGMATICPLAY_222x296_02.png`） · 3（本地验收包 `outputs/phase1a3/independent/comparisons/PRAGMATICPLAY_222x296_03.png`） · 4（本地验收包 `outputs/phase1a3/independent/comparisons/PRAGMATICPLAY_222x296_04.png`） · 5（本地验收包 `outputs/phase1a3/independent/comparisons/PRAGMATICPLAY_222x296_05.png`）。
- 22 张需复核的原尺寸四栏明细（含 OCR 叠加图）（本地验收包 `outputs/phase1a3/issue_reviews`） · 独立 PP 无损 WebP 结果（本地验收包 `outputs/phase1a3/independent/results/PRAGMATICPLAY`）。

本阶段结果已冻结供验收。重点待确认事项是特色标签的标题归属、同名不同封面的命名后缀，以及修复疑难样本的人工验收标准。
