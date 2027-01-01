# 更新记录

## v2.1.0-experimental — 2027-01-02

- 实际发布三款独立GRU256/192/320 INT8成品及源码工具；权利人明确为本次自有权重选择Apache-2.0，词表和工具各自声明保留。
- 补核AISHELL发布方、许可及转写到intake链条；纠正aishell_dev是自定义说话人池，非官方dev。未保留原tgz只列追溯局限，不作为禁发依据。
- 加入manifest校验的字符到原生frontier推理入口、可复现打包、中英文成品指南和完整许可；不上传语料、Qwen、原始日志或运行库。
- 保留INT8全排序失败、旧test代理、256第三轮超12ms、回放/冷启动/端到端区别等限制；旧Release/tag和稳定Latest不变。


## v2.0.1-experimental — 2027-01-02

- 完成可移植训练/推理/图优化/Debug原生工具和中英文指南；原v2.0.0标签保持不动，新预发布仅含源码工具。
- 修复原生libonnxruntime.so.1查找：检查DT_NEEDED、SONAME、架构、版本及实际API兼容性，仅建私有忽略目录链接和进程局部搜索路径。
- 三宽度原创样例完成CPU短训练、评测、校准、导出和解包推理；中断后的原生核对单独续接通过，原失败记录保留，未重训正式模型。
- 补充分轮/合并手机指标、冷状态、模拟回放和旧test限制；纠正192达到8ms的错误，INT8全排序门仍未过。
- 独立核对160620条CE来源及5483字符映射，纠正“语料全自产”和“整个混合词典”的误读；按文件区分Apache/LGPL。
- 三款权重等待AISHELL许可措辞与历史intake来源绑定核清；[审计](lm/DISTRIBUTION_AUDIT.md)分别说明训练、原数据、字符筛选与权重分发，不把原数据条件机械传递给权重。旧v1稳定Latest及附件保留。

## v2.0.0-experimental — 2027-01-01

- 仓库正式更名为 [`LIPiston/lince-ime-models`](https://github.com/LIPiston/lince-ime-models)，保留仓库历史、tag、issues 和旧 Release。
- 加入可复用的字符 GRU 训练流水线 [`lm/training/`](lm/training/)：显式输入转换、按 group 切分 train/tune/test、词表生成/加载、GRU192/256/320 训练、top1/3/8 评测、tune 校准、INT8 ONNX 导出与分数/排序验证。
- 加入原创微型样例和 CPU 冒烟命令；训练指南提供自己的获准语料替换方式、运行时接口和依赖版本。
- 发布公开 GRU v2 实验摘要，记录 OnePlus 7 独立 scorer 延迟、RSS、旧 test 诊断、INT8 完整排序门和模拟缓存回放限制。
- 初始标签未创建GitHub Release；当时的笼统词表许可表述已由v2.0.1审计纠正，本次不发布 GRU 权重、训练数据、Qwen 权重、失败 D 结果或原始日志。

## v1.0.0 — 2026-12-26

旧版稳定模型包保持原样，见 [v1.0.0 Release](https://github.com/LIPiston/lince-ime-models/releases/tag/v1.0.0)。旧附件不被本版本覆盖。
