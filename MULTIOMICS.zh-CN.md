# 六包多组学协作指南与 OmicVerse 调研

2026-12-20 · 架构修订版 0.3 · 对应本地六个 Python 项目

现在可以从同一份单细胞数据得到受体标签、按细胞群汇总的表达和空间参考，再把样本级指标与四种 bulk 测量按样本对齐，最后按供体比较。**一个研究项目负责定义配对关系，六个包分别负责分析和出图。** 先看[可运行示例](examples/six_packages.py)和[联测断言](tests/test_six_packages.py)。

## 一、第一次调研的结论如何落地

原设计 v0.2 建议用 Study 保存研究索引。本次把它实现为项目目录中的清单、对比定义和结果文件。用户已确认只有六包，因此没有增加第七个安装包。项目目录、发行名和导入名均为 `bulkscope`，不再保留旧名导入兼容。`perturbation` 目录中的发行名和导入名均为 `perturbation`。Canton 独立维护。

| 原来的协作缺口 | 已落地的接口 | 下游得到什么 |
|---|---|---|
| bulkscope 主要围绕基因表达，连续强度容易误入计数流程 | [bulkscope.multi](src/bulkscope/multi.py) 的 `assay`、`align`、`sample_table`、`compare_abundance` 和 `paired_changes` | 独立矩阵、覆盖表、指定尺度的样本指标、差异结果和供体配对表 |
| cellscope 的 pseudobulk 可同时包含多个细胞群，一个样本会出现多行 | [聚合](../cellscope/cellscope/tl/_pseudobulk.py)后用 [cs.io.to_bulkscope](../cellscope/cellscope/io/_results.py) 明确选择一个群 | 样本唯一的计数矩阵，带群名、细胞数阈值、原始层和校正来源 |
| RNA 与 VDJ 覆盖不同，按行赋值容易错位 | [iu.get.receptor_labels](../immune/src/immune/get.py) 以 RNA 为左表，验证共有细胞元数据 | `has_airr`、`airr:clone_id`、覆盖数，保留没有受体记录的细胞 |
| 空间点位无法直接与参考细胞一一对应 | [ss.external.prepare_reference / section_summary](../spatialscope/spatialscope/external/__init__.py) 校验参考层并按切片汇总 | 每个样本、切片、标签的平均相对 RNA 贡献及有效点位数 |
| 模型预测转 CSV 时，方向及单位容易随 attrs 丢失 | [result.effect_table](../perturbation/perturbation/_result.py) 导出显式字段 | 结果 ID、细胞群、目标、后端、效应类型、尺度、符号属性和预测标记 |
| 子集和类别顺序改变后会换色 | [ap.category_colors](../atopos/atopos/palettes.py) 固定标签到颜色的映射，各包接收 `palette` | 一套主题和颜色字典，专业图仍用各自的 `pl`，最后由 `ap.save` 导出 |

## 二、第二次调研 · OmicVerse 的取舍

源码基线采用 [OmicVerse v2.5.0 发布记录](https://github.com/omicverse/omicverse/releases/tag/v2.5.0)。下表源码链接固定在该标签，教程链接指向会更新的 stable 文档。调研核对了代码和示例，未在本机安装或复跑 OmicVerse。

| 机制 | 可核实的做法 | 六包采取的方案及理由 |
|---|---|---|
| 公开接口与后端加载 | [顶层模块表](https://github.com/omicverse/omicverse/blob/v2.5.0/omicverse/__init__.py#L71-L104) 和 [属性加载](https://github.com/omicverse/omicverse/blob/v2.5.0/omicverse/__init__.py#L172-L210) 让 `ov.bulk`、`ov.single`、`ov.bulk2single`、`ov.space`、`ov.pp`、`ov.pl` 等从统一入口按需可用 | 保留各包已有 `io/pp/tl/pl` 习惯。在调用富集或交接时才加载 bulkscope。六包发布周期和 Python 版本约束不同，统一顶层导入会放大依赖冲突。 |
| 各组学的预处理 | [蛋白模块](https://github.com/omicverse/omicverse/blob/v2.5.0/omicverse/protein/__init__.py#L33-L100) 提供中位数、log2 和缺失处理等入口。[代谢模块](https://github.com/omicverse/omicverse/blob/v2.5.0/omicverse/metabol/__init__.py#L16-L100) 提供 PQN、TIC 等选择 | 先要求声明模态、尺度和 ID 类型。保留缺失，先提供已标准化丰度的比较。样本制备、内标和检出限决定具体归一化与填补策略，不设自动填补。 |
| 多视图对齐与结果交接 | [联合分析实现](https://github.com/omicverse/omicverse/blob/v2.5.0/omicverse/metabol/_integration.py#L53-L137) 要求至少两份视图且 `obs_names` 同序，按需复用单细胞模块的 pyMOFA，因子按样本重排写入 `obsm["X_mofa"]`。[配对教程](https://omicverse.readthedocs.io/en/stable/Tutorials-metabol/t_metabol_10_multiomics.html) 使用 30 个合成样本、20 个代谢物和 80 个基因 | 同样保留各自特征轴。`align` 先核对 ID 和元数据，再按第一份视图的样本顺序重排。交集分析额外输出覆盖表。这里实现的是样本对齐和配对汇总，未拟合 MOFA。 |
| 推断对应与实测配对 | [GLUE 与 MOFA 教程](https://omicverse.readthedocs.io/en/stable/Tutorials-single/t_mofa_glue.html) 展示了从未配对数据推断关联再进行整合的路径 | 只有已证实同一细胞的 RNA 和 VDJ 才用细胞 ID 连接。空间参考映射保留推断属性，禁止用最近邻补出实测受体或虚构配对样本。 |
| 绘图和类别颜色 | [绘图入口](https://github.com/omicverse/omicverse/blob/v2.5.0/omicverse/pl/__init__.py#L83-L165) 集中组织图形。[类别配色同步](https://github.com/omicverse/omicverse/blob/v2.5.0/omicverse/pl/_palette.py#L101-L143) 关联类别和 `uns` 中的颜色 | 六包既有 AnnData 也有结果表，项目持久化标签字典更便于跨对象复用。新增标签时传 `fixed=colors`，颜色不足会报错。 |
| 测试分层 | [代谢联合测试](https://github.com/omicverse/omicverse/blob/v2.5.0/tests/test_metabol_v04.py#L246-L281) 先验证单视图或样本不匹配，再按后端情况拟合。[蛋白测试](https://github.com/omicverse/omicverse/blob/v2.5.0/tests/test_protein.py#L83-L135) 用小数据检查处理步骤和矩阵层 | 核心测试直接覆盖乱序、缺测、重复 ID、错误尺度和读写。真实依赖齐全时再运行六包联测。不会因可选后端缺失而用模拟输出冒充其结果。 |

## 三、项目内怎样连起来

```text
配对 MuData
  gex ── cellscope ── 按样本和细胞群聚合 ──────┐
  airr ─ immune ───── 按细胞左连接，再汇总 ────┤
单细胞参考 ─ spatialscope ─ 切片指标 ──────────┼─ 样本指标表 ─ 供体内差值
四种 bulk ─ bulkscope ── 各自 QC、选择表达层 ──┘
独立的模拟扰动标签 ─ perturbation ─ 预测表，单列证据来源
各包的专业图 ─ atopos 的主题、固定配色和导出 ─ PDF / PNG
```

**识别观测单位。** `samples.csv` 一行一个 `sample_id`，同一个 `donor_id` 可以有不同时间点的样本。`measurements.csv` 用 `measurement_id` 标识样本的一项测量或派生结果，保留 `assay_id`、文件位置和可用的 `section_id`。示例中每种测量每样本一条，用 `assay:sample` 生成 ID。真实技术重复需另外标识并按实验方案处理，不能把同一供体的多次测量计作独立重复。

**按粒度交接。** 跨文库条码可能重复，先用文库加条码构建唯一细胞 ID。`paired.h5mu` 保留两个模态的原始覆盖，`receptors.csv` 的行顺序与 RNA 相同。克隆识别率以全部 RNA 细胞为分母，受体存在与成功赋予克隆是两个指标。空间点位 ID 加切片前缀，构图按切片分组。没有拟合结果的切片保留缺失。相对 RNA 贡献不能直接解释为细胞比例。示例每个样本一张切片，多切片数据须先明确按切片还是按有效点位加权。

**独立保留各自的矩阵。** `assay` 接收样本 × 特征的 DataFrame 与以样本 ID 为索引的元数据。`join="exact"` 默认要求样本集合相同。使用 `join="inner"` 时分析公共样本，`coverage` 保留并集上的有无测量。两份表都有供体、分组、时间点或组织信息时，已知值冲突就报错。缺一份测量、缺一个丰度值、某项实测为零分别记录。

| 模态 | 表达尺度与处理 | 特征空间 |
|---|---|---|
| RNA | 原始整数计数保存在 `layers["counts"]`，示例用 CPM 做描述性对照。原有 RNA 差异分析继续保留 | 明确基因 ID 及物种，跨表转换另留映射 |
| small RNA | 允许 counts、CPM、logCPM 或 log 表达，示例使用 CPM | 保留小 RNA 自身 ID，靶基因映射要另给证据 |
| protein | 输入已归一化的线性强度或 log2 强度 | 保留蛋白或蛋白组 ID，多对多基因映射需明确处理 |
| metabolite | 同为连续强度，允许缺失，分别报告特征与样本缺测数 | 记录代谢物数据库或峰 ID，不会自动作为基因提交 |

**明示比较方向。** `contrast=("condition", "post", "pre")` 表示 post 减 pre。`paired_changes` 按供体输出原尺度差值和实际样本对。`compare_abundance` 对已归一化的 log2 强度做配对 t 检验或独立样本 Welch 检验。线性输入需要指定 `offset` 并确保加偏移后为正。按特征保留完整配对，少于两对或统计量无效时标为 `untested`，BH 校正仅对本次测量内有效的 p 值执行。重复供体、批次、多时间点或非随机缺失应另行选择合适模型。示例用两个供体验证程序路径，无法评估真实统计功效。

**共享富集和结果接口。** [bulkscope.tl](src/bulkscope/tl.py) 的 `ora` / `gsea` / `score_gene_sets`（首个参数是 AnnData 或表格，用 `functools.singledispatch` 自动派发）由 [cellscope](../cellscope/cellscope/tl/_enrichment.py) 和 [perturbation](../perturbation/perturbation/tl/_enrichment.py) 按需复用。ORA 的背景取本次可检验、成功映射的特征，GSEA 保留完整合格排序及方向。小 RNA、蛋白或代谢物要使用匹配的特征集，或先明确映射并同步转换背景。无符号网络距离只能解释为变化幅度。通用 [GSEA 绘图](src/bulkscope/pl.py) 可直接接收表和 `profiles`，旧 AnnData 调用仍可用。

**追溯结果。** `uns["bulkscope"]` 保存测量定义和结果结构，`attrs["bulkscope"]` 保存表格级来源信息。示例把版本、比较方向、来源文件、表达层和配色写入 `manifest.json`，避免 CSV 丢掉 attrs。预测以 `prediction/result.json`、效应明细和 `predicted_effects.csv` 单独保留。模拟标签不覆盖样本的实测分组。

## 四、运行和复核

在六个目录的共同上级执行，建议新建 Python 3.12 环境。不要同时安装旧版包和新版 `bulkscope`；项目已统一使用 `bulkscope`，不再提供旧名导入兼容。

```sh
cd /home/tim/repo
python3.12 -m venv /tmp/six-omics-env
source /tmp/six-omics-env/bin/activate
python -m pip install -e ./atopos -e './bulkscope[enrichment,plot]' \
  -e './cellscope[differential,enrichment]' -e './immune[singlecell,plot]' \
  -e ./spatialscope -e './perturbation[enrichment]' pytest
MPLBACKEND=Agg python bulkscope/examples/six_packages.py ./six-demo
python -m pytest -q -rs bulkscope/tests/test_multi.py bulkscope/tests/test_six_packages.py
```

脚本仅生成合成数据，输出目录须为新路径。首次安装依赖需访问对应的软件源，分析示例无需下载数据。上述安装给出从源码启动的方法。本次实际验证使用临时 Python 3.12 环境和本地 wheel，复用了已安装的科学计算库。没有修改日常环境或向包索引发布。

- `sample_metrics.csv` 有 4 个样本、7 个指标。`pairs.csv` 记录 d0 的 s1 与 s0、d1 的 s3 与 s2。`paired_changes.csv` 是两组供体内差值。
- 96 个 RNA 细胞匹配 92 个受体记录。4 张切片各 16 个点，联测检查跨切片边数为零。故意缺失的一项代谢物只有一个完整配对，输出为未检验。
- `overview.pdf` 和 `overview.png` 展示细胞状态、克隆组成、空间映射、模拟扰动及按特征标准化的样本热图。热图的 z 分数仅用于显示，原始指标保留各自尺度。

| 测试范围 | 通过 | 跳过 |
|---|---:|---:|
| atopos 2.0.0 | 48 | 0 |
| bulkscope 0.2.0，含六包联测 | 103 | 18 |
| cellscope 1.3.0 | 182 | 41 |
| immune 0.6.0 | 108 | 1 |
| spatialscope 0.5.0 | 45 | 0 |
| perturbation 0.1.0 | 33 | 2 |
| 合计 | 519 | 62 |

分别在各目录运行 `python -m pytest -q -rs`，其中 bulkscope 额外指定 `--ignore=tests/test_release.py`。该文件依赖的 `scripts/release.py` 在现场缺失，因此发布测试未计入总数。另有 R/rpy2、CellBender、部分单细胞后端、外部作者对照源码、CellOracle 和 scTenifoldpy 等未覆盖。六包 wheel 单独安装后复跑了示例和联测，重复运行不累计入上表。此次同时修复了 immune 配对列在聚合时丢失，以及安装 Scanpy 后仅有 MEX 矩阵目录的 Visium 数据读取失败的问题。

## 五、应用边界

当前覆盖整理好的定量矩阵、身份对齐、统计交接和结果追踪。真实项目仍要根据检测平台确认质控、蛋白和代谢物归一化、峰注释、批次和缺失机制。没有新增原始质谱处理、自动跨物种转换、MOFA 或 GLUE 拟合。需要独立 Python 或 R 环境的后端通过 h5ad、h5mu、结果表及附带元数据交接。需要潜因子分析时，先检查覆盖表、共同样本数以及是否存在供体泄漏，再决定模型是否适用。
