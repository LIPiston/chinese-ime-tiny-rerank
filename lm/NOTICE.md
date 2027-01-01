# 字符 GRU 工具与实验第三方说明

- 复用本仓 `scripts/` 的词典、分句和切分工具，保留 LGPL-2.1-or-later 文件头。
- 官方 Qwen2.5-0.5B Base、Qwen2.5-1.5B Base：Apache-2.0；仅本地使用。模型及 tokenizer 的固定版本／校验值在 `pinned_models.py`。
- 已许可语料池为 AISHELL-1 既定 speaker 子集、CrossWOZ train、KdConv train；许可说明沿用本仓 `THIRD_PARTY_NOTICES.md`，语料不随代码分发。
- `llama.cpp`：MIT；工具 commit 固定并记录在量化 manifest，源码在忽略构建目录中。
- ONNX Runtime：MIT；PyTorch、Transformers 和其他依赖分别保留上游许可，未复制到跟踪代码中。
- `lm/training/` 下新增的可复用工具、原创微型样例和指南由本仓 `LICENSE` 的 Apache-2.0 覆盖；现有实验脚本保留各自 SPDX 头。
- 本轮本地实验使用的 AISHELL-1、CrossWOZ、KdConv 语料和 `rime-lince` 混合词表不随仓库或 Release 发布。`rime-lince` Credits 记录 GPL/LGPL、MIT、CC BY、CC BY-SA、研究用途限制和来源待恢复项目；无法据此给混合词表或派生 GRU 权重套 Apache-2.0/MIT。
- 因此不发布 GRU192/256/320 权重、训练数据、Qwen 权重、缓存、原始日志或未验收 D 产物。`v2.0.0-experimental` 只发布路径可配置的训练工具、原创样例、文档和公开实验摘要。
- 训练者必须逐项核验自己的语料、词表、依赖和派生权重许可；工具许可证不扩展到输入数据或训练产物。
