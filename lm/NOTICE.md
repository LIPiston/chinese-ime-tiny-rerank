# 字符 GRU 工具与实验来源和许可

本说明区分工具源码、原创样例、第三方运行时和实验权重；源码许可不会自动扩展到语料、词表或训练产物。

| 组成 | 来源与许可 | 本次公开内容 |
| --- | --- | --- |
| `training/model.py`、`pipeline.py`、`optimize.py`、`native/`、`native_check.py`、`smoke.py` | 从本仓本地 GRU 实验和原 LGPL 工具适配；保留 **LGPL-2.1-or-later** | 对应完整源码和构建文件 |
| `training/data.py`、`infer.py`、`pretrained.py`、`runtime.py`、`test_data.py`、原创24行 `sample/tiny.jsonl`、指南与清单 | 本仓新增；**Apache-2.0** | 源码、原创样例、文档 |
| PyTorch / ONNX / ONNX Runtime / NumPy | 各自上游许可证；通过依赖安装，不复制第三方库 | 依赖版本与安装说明 |
| Qwen2.5 Base / llama.cpp | 历史本地对照工具；分别 Apache-2.0 / MIT | 不包含其权重、tokenizer 或第三方源码 |
| AISHELL-1 / KdConv / CrossWOZ | CE原句来源；KdConv/CrossWOZ根Apache-2.0；AISHELL发布方、官方元数据及本地v0.8转写/intake链已补充核实，三来源均明示Apache-2.0 | 不包含语料、对话或样本 |
| 历史5483字符词表 | 与v1包逐字节一致，是官方MiniRBT词表有序子集；历史词典只提供字符筛选集合，不是整个词典 | 模型包附带此字符映射、上游归属与Apache-2.0文本；源码包不含历史映射 |

LGPL 源码的适配保留了原来的 GRU 公式、图分割思路和独立测试器；修改包括路径参数化、可配置词表大小、训练/校准绑定检查、私有运行时准备和微型验证。许可证全文见根目录 [`LICENSE`](../LICENSE)、[`LGPL-2.1-or-later`](../LICENSES/LGPL-2.1-or-later.txt) 和 [`GPL-2.0-or-later`](../LICENSES/GPL-2.0-or-later.txt)。依赖没有静态链接或打包进源码资产。

GRU192/256/320 从随机初始化训练，无 MiniRBT/Qwen 权重，也未消费未验收D标签。输入来源许可补充核对通过，见 [`DISTRIBUTION_AUDIT.md`](DISTRIBUTION_AUDIT.md)。权利人于2027-01-02明确将本次三款自训练权重以Apache-2.0发布，完整文本记录在各成品 `WEIGHTS_LICENSE.txt`；不由语料许可推导。成品包附完整必要声明、5483字符映射、原始INT8及优化四图、配置和代理校准参数；不含语料或原始日志。

v2.0.1 是保留的源码预发布，v2.1.0 的三个 `gru*-int8` 成品与 `source-tools` 资产明确区分。旧v1资产及其历史说明不覆盖，早先LOCAL-ONLY审计包不直接上传。

English: the original-model/optimization/native adaptations retain LGPL-2.1-or-later; new data/inference/runtime adapters, original sample and documentation use Apache-2.0. The separate model bundles carry the owner's explicit Apache-2.0 grant for these weights, an Apache-attributed pruned MiniRBT character map and complete tool notices. Source tools do not relicense model weights. Corpora, Qwen, rejected D artifacts, runtime libraries and raw logs are excluded. The original AISHELL input-source hold is resolved by the publisher and transcript/intake evidence in the audit; the missing tgz is only a historical traceability limitation.
