# 更新记录

## v2.0.0-experimental — 2027-01-01

- 仓库正式更名为 [`LIPiston/lince-ime-models`](https://github.com/LIPiston/lince-ime-models)，保留仓库历史、tag、issues 和旧 Release。
- 加入可复用的字符 GRU 训练流水线 [`lm/training/`](lm/training/)：显式输入转换、按 group 切分 train/tune/test、词表生成/加载、GRU192/256/320 训练、top1/3/8 评测、tune 校准、INT8 ONNX 导出与分数/排序验证。
- 加入原创微型样例和 CPU 冒烟命令；训练指南提供自己的获准语料替换方式、运行时接口和依赖版本。
- 发布公开 GRU v2 实验摘要，记录 OnePlus 7 独立 scorer 延迟、RSS、旧 test 诊断、INT8 完整排序门和模拟缓存回放限制。
- 本实验使用的混合来源词表和语料没有足够清晰的公开再分发依据，因此本版本不发布 GRU 权重、训练数据、Qwen 权重、失败 D 结果或原始日志。

## v1.0.0 — 2026-12-26

旧版稳定模型包保持原样，见 [v1.0.0 Release](https://github.com/LIPiston/lince-ime-models/releases/tag/v1.0.0)。旧附件不被本版本覆盖。
