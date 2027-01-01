# v2 分发审计 / Distribution audit

核对日期：2027-01-02。v2.0.1-experimental 源码预发布的历史记录保留；补充来源和许可审计后，v2.1.0-experimental 准备三款真实 GRU INT8 成品及工具。源码许可、语料使用、原数据再分发、字符词表、衍生权重分别判断；数据许可不替权利人选择权重许可。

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

| 官方来源 | 本次查到的明示许可 | 使用及分发依据 |
| --- | --- | --- |
| [AISHELL-1 / OpenSLR 33](https://www.openslr.org/33/) | 页面 License 栏为 Apache License v2.0；下载项明确包含 speech data and transcripts | [官方镜像 info.txt](https://openslr.elda.org/resources/33/info.txt) 同样明示 Apache License v.2.0；[原发布团队论文第1节](https://arxiv.org/html/1709.05522v1#S1) 直接称 under Apache 2.0 license。“free for academic use”不是 academic only，未见禁止商业训练或权重发布条款。转写与冻结输入绑定证据如下；不再据此暂缓权重。 |
| [KdConv](https://github.com/thu-coai/KdConv) | 仓库根 [Apache-2.0 LICENSE](https://github.com/thu-coai/KdConv/blob/master/LICENSE)，README 明确 `data/` 提供 train/dev/test | 覆盖官方仓库发布内容，未发现数据目录另列限制。本轮仅 train；这是可许可输入的证据，不是所有模型产物权利的自动担保。本次不再分发原语料。 |
| [CrossWOZ](https://github.com/thu-coai/CrossWOZ) | 仓库根 [Apache-2.0 LICENSE](https://github.com/thu-coai/CrossWOZ/blob/master/LICENSE)，README 指向 `data/crosswoz` | 同上；本轮仅 train。 |

语料再分发、训练使用与权重许可是三个问题。当前输入来源许可审查通过，不代表把数据许可自动套给自训练权重；每个公开模型包须由权利人单独明确权重许可，并保留词表及工具的第三方声明。

## AISHELL 本地链条补充核对

独立审计比对了以下证据；只公布计数、固定版本和哈希，不打包转写：

- 冻结 train CE 中 AISHELL 的 **92,510 条 speaker + target 全部唯一对应本地 v0.8 转写**，涉及 **283 位说话人**。
- 原转写 SHA256：`b5f33b9e0b47548e20a5ea4e504297f80df41d559133924c4e5b7b544c15b5c4`；Git blob：`05217b79e3df3f9ea07f667bf028e7b1a4e39d2a`。与 [AISHELL/AISHELL-1 固定 revision](https://huggingface.co/datasets/AISHELL/AISHELL-1/tree/bbe295d530192a4cd41644b711c9aecd087df653) 的同名转写文件一致。
- 按历史步骤去空白、按序文本去重，重建 intake 与冻结输入逐字节一致，SHA256：`ea978d5371c0095777d8acbae6ae5bd6497f01033506251c356dacfffb5123dd`。
- 冻结 CE 全文件 SHA256 仍为上面的 `e565bcbe...`，未改训练样本、模型、阈值或测试结果。

`aishell_dev` 是**本项目自定义说话人划分**的历史池名，不是官方 dev，283 也不是官方 dev 说话人数。原始 tgz 未保留，因此不声称独立核验过官方归档；这属于历史追溯局限，不作为许可禁发条件。先前把 Apache 与 academic 措辞列为未决项的说明由本节更新，旧源码发布资产不覆盖。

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
| GRU192 / GRU256 / GRU320 | 随机初始化、本地 CE 自训练；输入来源许可核对通过。权利人于2027-01-02明确将三款自有权重以Apache-2.0公开发布，各包附WEIGHTS_LICENSE完整文本；这是独立授权，不以训练数据许可代选。 |
| 新增工具源码及构建文件 | Apache-2.0 新增部分、LGPL-2.1-or-later 适配部分按文件 SPDX 发布，完整许可文本随附，见 [NOTICE](NOTICE.md)。 |
| 原创24行微型样例 | Apache-2.0；为演示新写，非原语料或个人记录，不是质量基准。 |
| Qwen / 教师标签 / 失败D / 历史完整语料 | 不包含于任何新公开资产。历史裁剪字符映射只进入模型包，不进入 source-tools。 |

先前本地审计包显式标记 `LOCAL-ONLY-NOT-CLEARED-FOR-DISTRIBUTION`，作为历史证据保留且不直接上传；公开成品采用新独立包、完整声明和校验和。旧 v1 与 v2.0.1 附件按历史保留，不覆盖，也不通过本审计重新授予旧附件许可。

English: the 160,620 CE rows comprise AISHELL-1 (92,510), KdConv (46,728) and CrossWOZ (21,382), not wholly original text; rejected D labels were never consumed. All three corpora explicitly publish Apache-2.0. OpenSLR metadata and the original AISHELL authors confirm the license; “free for academic use” is not an academic-only restriction. The audit uniquely matches all 92,510 speaker/target pairs (283 speakers) to v0.8 transcripts, binds the fixed upstream file and reconstructed intake by the hashes above, and retains the unchanged CE hash. The local name aishell_dev denotes a custom speaker split, not official dev. No official tgz verification is claimed. The 5,483-token map is an ordered subset of the Apache-declared official MiniRBT vocabulary, reused byte-for-byte from v1, not a mixed-dictionary copy. These findings resolve the former input-source/license hold; they do not automatically choose a license for self-trained weights. The owner explicitly selected Apache-2.0 for all three self-trained weights on 2027-01-02; each model bundle records that separate grant and distinct map/tool notices. Source assets exclude historical maps and weights; model assets include the required character map, never corpora/Qwen/raw logs. Historical releases and local audit-only packages remain unchanged.
