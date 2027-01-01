# v2 分发审计 / Distribution audit

核对日期：2027-01-01。本次发布 **v2.0.1-experimental 源码工具包**。GRU192/256/320 暂不公开上传：这是待核实状态，不是认定语料许可禁止训练或禁止发布权重。源码许可、语料使用、原数据再分发、字符词表、衍生权重必须分别判断。

## 实际消费了什么

逐行统计冻结 `train_ce.jsonl.gz`，并核对冻结 manifest 的 SHA256：

| 来源 group 前缀 | CE 句行数 |
| --- | ---: |
| AISHELL-1 `aishell_dev` | 92,510 |
| KdConv `film_train` | 24,219 |
| KdConv `music_train` | 12,703 |
| KdConv `travel_train` | 9,806 |
| CrossWOZ `crosswoz_train` | 21,382 |
| 总计 | 160,620 |

KdConv 合计 **46,728**。这是分句去重后的 CE 行数，不是对话数或采样训练次数；train 有 7,359 个来源组。CE 文件 SHA256 为 `e565bcbe2b3efa3b890de15bb8eb9fa2581d63c91ceab2b54a1f3bb296f54b5d`。自建同音竞争组及分词/词频代理由脚本合成，**不意味着 CE 原句是原创**。C192/256/320 通过原句 CE 训练；D 教师验收未过，其标签未消费，不能把它们称为本轮 GRU 的训练来源。三款均从随机初始化训练，不含 Qwen 或 MiniRBT 预训练权重。

## 语料许可及覆盖范围

| 官方来源 | 本次查到的明示许可 | 使用、分发及待核实项 |
| --- | --- | --- |
| [AISHELL-1 / OpenSLR 33](https://www.openslr.org/33/) | 页面 License 栏为 Apache License v2.0；下载项明确包含 speech data and transcripts；同页介绍另写 “free for academic use” | Apache 表述支持许可使用，但不能擅自解释同页措辞是否另有限制。本地 intake 为转换后的转写，已有冻结文件哈希；尚缺原始归档版本/转写到 intake 的可复核绑定记录，以及上述措辞对公开衍生权重是否有额外条件的明确依据。暂缓三款权重上传；不据此断言禁止训练、禁止商业使用或权重必然受限。 |
| [KdConv](https://github.com/thu-coai/KdConv) | 仓库根 [Apache-2.0 LICENSE](https://github.com/thu-coai/KdConv/blob/master/LICENSE)，README 明确 `data/` 提供 train/dev/test | 覆盖官方仓库发布内容，未发现数据目录另列限制。本轮仅 train；这是可许可输入的证据，不是所有模型产物权利的自动担保。本次不再分发原语料。 |
| [CrossWOZ](https://github.com/thu-coai/CrossWOZ) | 仓库根 [Apache-2.0 LICENSE](https://github.com/thu-coai/CrossWOZ/blob/master/LICENSE)，README 指向 `data/crosswoz` | 同上；本轮仅 train。 |

语料不能直接再分发并不自动意味着权重不能发布，反过来可以训练也不自动清除所有公开分发义务。此处暂缓依据是具体证据和表述尚未核清，不是从原句或词典许可机械推导模型许可。

## 5483 项词表核对

`lm/build_data.py` 实际从旧 `minirbt-h256-v1.zip` 读取 `vocab-pruned.txt`，没有把整个 `rime-lince` 词典复制为词表。核对结果：

- 冻结词表与 v1 包逐字节一致：21,808 bytes / 5,483 项，SHA256 `79996a129ce4a666c93003baaa6a90585f7fa6961987c5b40947d9dac3b955eb`。
- 对照官方 [hfl/minirbt-h256 固定 revision](https://huggingface.co/hfl/minirbt-h256/tree/446e1b4012b10946f479563005700c54c9db3f7c)，其模型卡声明 Apache-2.0；`vocab.txt` 为 109,540 bytes / 21,130 项，SHA256 `45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c`。5483 项全是该表的严格有序子集，仅含单字符和五个特殊 token，无词频、拼音、多字词条或对话。
- 旧 [`export_tiny_reranker_onnx.py`](../scripts/export_tiny_reranker_onnx.py) 按原 token ID 顺序保留特殊 token、ASCII、指定标点，以及出现在参考 base/ext 词典中的单字符。词典在这里提供字符筛选集合；候选合成另使用词典分词、读音及频率，二者不要混为一谈。
- 没有在本次许可审查中重新读取相邻生产词典，故未声称从当年字典快照独立重建过筛选集合；冻结 manifest 有其 SHA。官方文件有21,130行但21,128个不同字符串（空字符串出现3次），解释了旧文档的21,128去重token口径；物理行数与唯一token数分开记录。

以上支持把它描述为上游词表的裁剪字符映射；**撤回“混合词典全文及所有许可必然传递给 GRU 权重”的笼统说法**。仅凭字符筛选曾参考混合词典，不能判定权重禁止分发。当前没有把词典 Credits 中的所有条款作为独立的权重禁令。公开工具从用户自带 train 文本生成新词表，不包含历史5483映射。

## 本次实际分发范围

| 组成 | 判断 |
| --- | --- |
| GRU192 / GRU256 / GRU320 | 本地训练、自有产物；同用上述 CE 和映射，因此三款公开上传均等待 AISHELL 来源绑定和许可措辞核清。未擅自指定权重开源许可。 |
| 新增工具源码及构建文件 | Apache-2.0 新增部分、LGPL-2.1-or-later 适配部分按文件 SPDX 发布，完整许可文本随附，见 [NOTICE](NOTICE.md)。 |
| 原创24行微型样例 | Apache-2.0；为演示新写，非原语料或个人记录，不是质量基准。 |
| Qwen / 教师标签 / 失败D / 历史完整语料及词表 | 不包含于公开源码资产。 |

本地审计包显式标记 `LOCAL-ONLY-NOT-CLEARED-FOR-DISTRIBUTION`，只供校验和及解包推理核对，不上传。旧 v1 附件按原历史保留；这里既不重授旧附件许可，也不把它们的历史声明当作新 GRU 权利已核清的证据。

English: the 160,620 CE rows come from AISHELL-1 (92,510), KdConv (46,728) and CrossWOZ (21,382), not wholly original synthetic text. Candidate competition was synthesized, while D teacher labels were not consumed. The 5,483-token map is byte-identical to the old v1 bundle and an ordered subset of the Apache-declared official MiniRBT vocabulary, not a copy of the mixed dictionary. Dictionary-assisted character selection does not automatically impose all dictionary terms on trained weights. KdConv and CrossWOZ publish root Apache-2.0 licenses; OpenSLR33 declares Apache-2.0 for speech/transcripts but also says “free for academic use.” The unresolved items are reconciling that wording and binding the historical converted intake to a specific source archive/transcript. All three GRU uploads are deferred pending those checks, without asserting that training or weight distribution is prohibited. This prerelease distributes reusable source tools only.
