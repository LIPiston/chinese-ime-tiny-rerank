# 源码工具验证记录 / Source-tool validation

验证于2027-01-01开始，2027-01-02完成修复与发布核对。它验证原创样例和可移植工具，不代表正式GRU权重的质量、手机速度或生产输入法验收。

## 干净源码与实际范围

只提取拟提交文件到独立目录，工作目录设为该目录，清空PYTHONPATH、关闭user site；源码不从原工作区导入。依赖沿用已安装解释器，只读复用，**不是新建网络安装依赖的干净环境测试**。Python3.12、torch2.11.0+cu128（CPU执行）、NumPy2.5.5、ONNX1.24.0、ORT1.32.0；完整版本清单见[requirements-tested.txt](../training/requirements-tested.txt)。

24行原创样例得到train11/tune8/test4，去重移除1行，train-only词表94项。三宽度分别只做3步CPU样例训练，完成评测、tune校准、FP32/动态INT8导出、四图优化和复制解包推理。此验证没有重新训练正式模型。

| 宽度 | FP32最大总分差 | INT8最大总分差 | 样例全排序一致率 | 解包后输出 |
| --- | ---: | ---: | ---: | --- |
| 192 | 4.76837158203125e-7 | 0.004218578338623047 | 100% | 相同 |
| 256 | 4.76837158203125e-7 | 0.0018367767333984375 | 100% | 相同 |
| 320 | 4.76837158203125e-7 | 0.0028743743896484375 | 100% | 相同 |

每宽度tune8组/24候选。FP32/INT8是逐候选batch1与完整PyTorch对照；不把样例通过扩展为真实frontier量化质量通过。真实正式模型完整排序门仍失败。三项数据单元测试通过；非tune校准与同大小但重排词表的负例均按预期拒绝。

## 保留的中断及私有运行时修复

原始Debug原生构建成功，但首次运行因`libonnxruntime.so.1`查找失败以127退出；原失败日志保留，**原整次smoke没有成功返回**。本次未覆盖日志或重训，而是接续已保存样例模型做原生核对。

- 可执行文件DT_NEEDED要求`libonnxruntime.so.1`；实际库SONAME相同，两者均ELF64 x86-64。
- 实际库版本1.32.0；构建头API21，运行时实际调用`GetApi(21)`非空。是已验证的API兼容，不是宣称头和库发布版本完全相同。
- 实际库SHA256：`6c1585d1bbf45b0712ea4a21b705c5fcb4ba04ff2e30f1fbf81a49faf658638f`。
- [runtime.py](../training/runtime.py)只在仓库忽略目录建立私有SONAME链接，并为单个子进程设置LD_LIBRARY_PATH；没有系统安装、sudo、共享环境写入或缓存改动。版本/架构/SONAME/API不匹配直接拒绝。
- [native_check.py](../training/native_check.py)对每个事件、候选分数和稳定完整排序逐项核对，要求全有限、最大差严格小于1e-5。三宽度各8组/24候选的原INT8图对优化图cache0/cache1均最大差0、全排序一致，全部通过。

源码包的最终解包导入、数据单元测试、同一保存模型推理和原生对照另在新目录复核；没有用原实验忽略目录中的脚本替代分发源码。可重复命令见[中文指南](../TRAINING_GUIDE.md) / [English guide](../TRAINING_GUIDE_en.md)。原生依赖须由使用者从官方渠道安装/取得，源码资产不携带ORT库或第三方头文件。

## 发布边界

v2.0.1-experimental为源码工具预发布；旧v2.0.0标签保持原指向。公开包不含正式权重、历史词表、语料、原始训练/设备日志或Qwen。当时的待核来源问题已由[后续审计](../DISTRIBUTION_AUDIT.md)更新；新成品另发v2.1.0，原源码资产不覆盖。原创样例权重只在本地用于测试，不是正式可用成品。

English: all three widths completed preparation, three CPU sample-training steps, evaluation, tune-only calibration, FP32/INT8 export, graph optimization and copied-bundle inference from a source-only clean tree, reusing installed dependencies read-only. The original overall smoke stopped at native loading (exit127); it was not relabeled successful. A validated private SONAME link and process-local library path fixed the loader, and native checks resumed on saved outputs without retraining. Every width passed8groups/24candidates with zero score difference and identical full order for optimized cache0/cache1 against the original graph. This is host/source validation, not a fresh dependency-install test, production quality acceptance or new phone benchmarking.
