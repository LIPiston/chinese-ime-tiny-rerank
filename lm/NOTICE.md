# 字符 GRU 工具与实验来源和许可

本说明区分工具源码、原创样例、第三方运行时和实验权重；源码许可不会自动扩展到语料、词表或训练产物。

| 组成 | 来源与许可 | 本次公开内容 |
| --- | --- | --- |
| `training/model.py`、`pipeline.py`、`optimize.py`、`native/`、`native_check.py`、`smoke.py` | 从本仓本地 GRU 实验和原 LGPL 工具适配；保留 **LGPL-2.1-or-later** | 对应完整源码和构建文件 |
| `training/data.py`、`infer.py`、`runtime.py`、`test_data.py`、原创24行 `sample/tiny.jsonl`、指南与清单 | 本仓新增；**Apache-2.0** | 源码、原创样例、文档 |
| PyTorch / ONNX / ONNX Runtime / NumPy | 各自上游许可证；通过依赖安装，不复制第三方库 | 依赖版本与安装说明 |
| Qwen2.5 Base / llama.cpp | 历史本地对照工具；分别 Apache-2.0 / MIT | 不包含其权重、tokenizer 或第三方源码 |
| AISHELL-1 / KdConv / CrossWOZ | CE原句来源；KdConv/CrossWOZ根Apache-2.0；AISHELL官方Apache栏与academic用语及intake绑定待核清 | 不包含语料、对话或样本 |
| 历史5483字符词表 | 与v1包逐字节一致，是官方MiniRBT词表有序子集；历史词典只提供字符筛选集合，不是整个词典 | **不公开分发词表或据此训练的 GRU 权重** |

LGPL 源码的适配保留了原来的 GRU 公式、图分割思路和独立测试器；修改包括路径参数化、可配置词表大小、训练/校准绑定检查、私有运行时准备和微型验证。许可证全文见根目录 [`LICENSE`](../LICENSE)、[`LGPL-2.1-or-later`](../LICENSES/LGPL-2.1-or-later.txt) 和 [`GPL-2.0-or-later`](../LICENSES/GPL-2.0-or-later.txt)。依赖没有静态链接或打包进源码资产。

GRU192、256、320 的权重上传暂缓，具体待核实项是 AISHELL 官方许可措辞和历史 intake 的来源绑定；不从字符筛选来源自动推导权重禁止分发。本次 `v2.0.1-experimental` 发布的是**源码工具预发布**，不是模型下载包；本地模型审计包也不获自动分发授权。完整边界见 [`DISTRIBUTION_AUDIT.md`](DISTRIBUTION_AUDIT.md)。旧版 v1 已发布资产和其历史声明保持不变，不据此为新增 GRU 权重背书。

English: derived training/model/optimization/native tools retain LGPL-2.1-or-later; the new data converter, minimal scorer, private-runtime helper, tests, original sample and documentation use Apache-2.0. The release contains source only. Experimental GRU weights and the historical character map are excluded; weight uploads await the specific AISHELL wording/source-binding checks in the audit; no license is granted for them by this notice.
