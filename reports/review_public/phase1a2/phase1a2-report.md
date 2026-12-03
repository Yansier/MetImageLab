# MetImageLab Phase 1A.2 执行报告

PP 首次独立验证的初步可直接使用候选为 **16/40（40%）**，两批都是 8/20。40 张全部通过技术完整性检查。独立样本低于 32/40 的视觉参考线，也没有达到 34/40 的优先目标。建议暂缓进入 Phase 1B-PP，先明确重复英文标识的保留范围，并解决较常见的阴影残留和复杂背景修复问题。初步分级供负责人验收使用。

## 抽样与冻结参数

以 PP_ZH 的 619 个 WebP 路径为起点，排除 Phase 1A 检查过的 72 个候选路径。排除清单同时核对了原有 18 个样本和早期 OCR 探针。使用固定种子 `2026120302`，从余下 547 个路径均匀随机抽出 96 张。将图像统一到 222×296，仅计算全图和标题带的灰度 Laplacian 平均绝对响应，排序后切成四层，每层随机取 10 张。排除了与旧 18 张样本或本次已选图 SHA-256 相同的文件。

每层向两批各分配 5 张，得到两个各 20 张的独立批次。共 40 张不同 SHA-256，均为 222×296 RGB。实际覆盖了平滑渐变、人物与物体覆盖、多行中英混排以及复杂的衣物和场景纹理。抽样时没有使用 OCR 命中、修复结果或人工难易标签进行取舍。源文件哈希、排除名单、96 个候选的复杂度及最终分层见 [sample_manifest.json](sample_manifest.json)。

处理参数直接读取 [Phase 1A.1 PP 运行记录](../phase1a1/PP_ZH/run_summary.json)。RapidOCR 两倍检测，底部 45% 为目标候选区，保留底部 11% 及区外 OCR 框，采用 `light` 字形遮罩、2 像素膨胀和 25% 面积上限。混合引擎根据和上一阶段相同的平滑度条件选择局部二次曲面拟合或原尺寸 LaMa，并进行残留二次 OCR。首轮产物和视觉判断均来自同一套冻结参数。模型、核心脚本哈希和参数见 [frozen_settings.json](frozen_settings.json)。

## PP 自动结果与视觉验收

| 批次 | 自动完成待视觉 | 自动标记需审核 | 技术失败 | 初步可直接使用候选 | 视觉需修复 |
|---|---:|---:|---:|---:|---:|
| 第一批 | 20 | 0 | 0 | 8 | 12 |
| 第二批 | 19 | 1 | 0 | 8 | 12 |
| 合计 | 39 | 1 | 0 | 16 | 24 |

目视分级在 222×296 原尺寸下检查可辨字影、明显色块、身体或道具结构损伤、保护内容和目标漏检。边界案例再看逐张放大对比。两批逐图数据分别在 [第一批 results.csv](batch_01/results.csv) 和 [第二批 results.csv](batch_02/results.csv)。检查结果、主要失败和伴随现象见 [visual_review.csv](visual_review.csv)。

| 主要问题 | 张数 | 实际观察 |
|---|---:|---|
| 文字残影 | 10 | 白色笔画大多移除，原来的宽描边、暗字或下行轮廓仍可见 |
| 英文标识范围待确认 | 6 | 重复出现的 MEGAWAYS／MEGAWAYS 2 随标题被遮罩。按需确认的内容保守排除，部分图片同时有残影或结构异常 |
| 色块或纹理断裂 | 4 | 渐变中出现补块，或平滑拟合抹除了红色背景的横纹连续性 |
| 人物或物体结构损伤 | 3 | 裤腿、衣饰或前景纹理重建不连贯 |
| 目标框选择异常 | 1 | `ppcs5triple8gold.webp` 的嵌图 GOLD 被选为目标框，触发保护冲突和遮罩异常。保守遮罩跳过了这个异常框，目视大标仍保留 |
| 目标标题整行漏检 | 0 | 40 张均检测到独立标题区域，未见整行缺框。字影覆盖不足按残影计 |

原图的 PRAGMATIC PLAY 厂商页脚在 40 张结果中均保留，已定义保护区像素完全一致。6 张 MEGAWAYS 案例显示，几何保护无法判断重复英文标识的语义归属。未经确认，这六张不列为候选。即使把它们全部计入候选，也只有 22/40，仍不足以达到 32 张。二次 OCR 的疑似残留计数为 0，视觉仍发现暗影，说明该自动信号不足以筛出低对比残留。

## 串行性能及资源使用

复用项目 Python 3.11.9、PyTorch 2.0.1+cu117、CUDA 11.7、MX450、本地 RapidOCR 和同一 LaMa 权重。在一个进程内串行执行两个 20 张批次，共享一次模型初始化。38 张用 CUDA LaMa，2 张用 CPU 局部二次曲面拟合。

| 批次 | 处理耗时（秒） | 单图平均 / 中位（秒） | CPU 时间（秒） | 采样最大 RSS（MiB） | PyTorch 分配显存峰值（MiB） |
|---|---:|---:|---:|---:|---:|
| 第一批 | 32.50 | 1.625 / 0.960 | 70.61 | 2836.41 | 231.30 |
| 第二批 | 31.13 | 1.556 / 1.602 | 83.02 | 2836.67 | 231.30 |
| 合计 | 63.63 | 1.591 / 1.097 | 153.63 | 2836.67 | 231.30 |

OCR 初始化 0.237 秒，LaMa 加载 3.154 秒。批次耗时包含检测、修复、二次 OCR 和逐图文件写入，不含加载、验收联系表和独立复核。两张冷启动样本抬高了第一批平均值。逐图记录的平均初检、修复和二次检测耗时分别为 0.390、0.418、0.397 秒。CPU 时间累计各线程的用量，GPU 利用率未持续采样。

## 强制技术指标与自动化

- 40/40 原始样本及工作区副本的 SHA-256 与抽样记录一致。另查素材根目录下五个目录共 966 个文件的相对路径、大小和修改时间，复查一致。其余未抽样图片采用元数据校验。
- 40/40 PNG 可重新解码、尺寸一致，遮罩为二值。遮罩外变化、保护区变化、遮罩与保护区交集的像素数均为 0。见 [integrity_check.json](integrity_check.json)。
- 现有 15 项测试全部通过，覆盖坏图及哈希读取故障后继续处理、路径越界、Windows junction、硬链接、透明通道和同名冲突。实测重复运行拒绝覆盖首轮目录，复核了已存在结果的哈希。依赖检查通过。
- `big-lama.pt` 的 SHA-256 与 Phase 1A.1 一致，商业授权仍待单独确认。

## 跨素材复查与远程验收材料

四组仅复查 Phase 1A.1 原有结果。9GAME 主要问题是低对比阴影，CQ9 的版式筛选有效但复杂底图仍有色块，JDB 还涉及混排标签范围和纹理修复，PG 主要是衣物、纹饰重建及残影。完整的识别框、遮罩和修复阶段诊断见 [跨素材诊断](cross_diagnosis.md)。JDB 的 X-HUGE、X-Lock 按保留内容呈现，三张有问题的历史结果仅在诊断证据页保留。

每张联系表含 4 张样本，尺寸为 1374×727，原图、遮罩、结果面板均以 222×296 原尺寸显示。

| 材料 | 文件 |
|---|---|
| PP 第一批短联系表 | 1（本地验收包 `outputs/phase1a2/PP_ZH/review/batch_01_222x296_01.png`） · 2（本地验收包 `outputs/phase1a2/PP_ZH/review/batch_01_222x296_02.png`） · 3（本地验收包 `outputs/phase1a2/PP_ZH/review/batch_01_222x296_03.png`） · 4（本地验收包 `outputs/phase1a2/PP_ZH/review/batch_01_222x296_04.png`） · 5（本地验收包 `outputs/phase1a2/PP_ZH/review/batch_01_222x296_05.png`） |
| PP 第二批短联系表 | 1（本地验收包 `outputs/phase1a2/PP_ZH/review/batch_02_222x296_01.png`） · 2（本地验收包 `outputs/phase1a2/PP_ZH/review/batch_02_222x296_02.png`） · 3（本地验收包 `outputs/phase1a2/PP_ZH/review/batch_02_222x296_03.png`） · 4（本地验收包 `outputs/phase1a2/PP_ZH/review/batch_02_222x296_04.png`） · 5（本地验收包 `outputs/phase1a2/PP_ZH/review/batch_02_222x296_05.png`） |
| PP 24 张视觉失败的原尺寸三栏图 | 第一批 12 张（本地验收包 `outputs/phase1a2/PP_ZH/failures/batch_01`） · 第二批 12 张（本地验收包 `outputs/phase1a2/PP_ZH/failures/batch_02`） |
| Phase 1A.1 的三张 PP 疑难图，新旧原尺寸五栏对比 | 火与冰（本地验收包 `outputs/phase1a2/PP_ZH/legacy/ppvs10fireice_new_vs_old.png`） · 网络大劫案（本地验收包 `outputs/phase1a2/PP_ZH/legacy/ppvs20cbrhst_new_vs_old.png`） · 巴厘之龙（本地验收包 `outputs/phase1a2/PP_ZH/legacy/ppvs5balidragon_new_vs_old.png`） |
| 其他四组 | 9GAME（本地验收包 `outputs/phase1a2/cross/9GAME_contact_sheet.png`） · CQ9（本地验收包 `outputs/phase1a2/cross/CQ9_contact_sheet.png`） · JDB（本地验收包 `outputs/phase1a2/cross/JDB_contact_sheet.png`） · PG（本地验收包 `outputs/phase1a2/cross/PG_contact_sheet.png`） |

独立源图副本位于 `samples/phase1a2/PP_ZH/batch_01`、`batch_02`。两批的完整掩码、保护掩码、叠加预览、结果和逐张对比位于 `outputs/phase1a2/PP_ZH/` 的对应批次目录。

## 停止结论

保留首次独立结果，后续如用这 40 张做定向优化，应另取新样本判断泛化效果。Phase 1A.2 到本地验收交付为止，等待 Met 和项目负责人确认。
