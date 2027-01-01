# GRU INT8 model-bundle notice / 成品包声明

## Self-trained weights / 自有权重

Copyright 2027 LIPiston / lince-ime-models contributors.

The owner expressly selected **Apache-2.0** for these three self-trained
GRU192/256/320 weights on 2027-01-02. This is an independent grant for the weight
files (`step-int8.onnx` and `graphs/*.onnx`), not a license inferred from training
data. See the complete `WEIGHTS_LICENSE.txt`. Models were randomly initialized
and CE-trained; no MiniRBT/Qwen pretrained weights or rejected D teacher labels
were consumed. Experimental release, without warranty; quality limitations below
and in the linked report remain applicable.

权利人明确授权本次三款自训练权重采用Apache-2.0；仅适用于这些权重，不能扩展为语料或其他组件重授权。

## Pruned character map / 裁剪字符映射

`vocab-pruned.txt` is a modified, ordered subset (5,483 entries) of the official
[hfl/minirbt-h256](https://huggingface.co/hfl/minirbt-h256/tree/446e1b4012b10946f479563005700c54c9db3f7c)
`vocab.txt`, whose model card declares Apache-2.0. Original model/vocabulary:
MiniRBT / HFL and iFLYTEK contributors; see the official
[MiniRBT project](https://github.com/iflytek/MiniRBT). The map was pruned by this
project and reused byte-for-byte from its v1 bundle; no MiniRBT model parameters
are included. Full Apache-2.0 text is in `LICENSES/Apache-2.0.txt`.

Map SHA256: `79996a129ce4a666c93003baaa6a90585f7fa6961987c5b40947d9dac3b955eb`.
Upstream vocab SHA256: `45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c`.

Historical pruning retained upstream token order, specials/ASCII/punctuation
and individual characters selected with a reference dictionary character set.
It does not include dictionary terms, readings, frequencies or full dictionary
text. This notice does not relicense that excluded dictionary.

## Tools / 工具

The adapted `native/gru.cpp` and `native/CMakeLists.txt` retain
**LGPL-2.1-or-later** (complete corresponding source is included); changes include
configurable paths/vocabulary/width and independent Debug use. The new
`scorer.py` and `runtime.py` adapters use **Apache-2.0**. File SPDX headers and
complete LGPL/GPL/Apache texts are included. Different components do not all
become Apache solely because the weights use Apache.

Runtime dependencies are **not bundled**: ONNX Runtime (Microsoft/contributors,
MIT), nlohmann/json (Niels Lohmann/contributors, MIT), and standard compiler/
Python dependencies retain their own upstream licenses. Obtain compatible
headers/libraries from official sources.

## Training sources / 训练来源（不随包分发）

- AISHELL-1: Beijing AISHELL Technology Co., Ltd. and original AISHELL authors;
  [OpenSLR33](https://www.openslr.org/33/),
  [metadata](https://openslr.elda.org/resources/33/info.txt),
  [original paper](https://arxiv.org/html/1709.05522v1#S1): Apache-2.0 explicitly
  covers speech and transcripts. This project used a custom speaker pool,
  historically called `aishell_dev`, **not the official dev split**.
- KdConv: THU-CoAI and authors, [official project](https://github.com/thu-coai/KdConv),
  root Apache-2.0 LICENSE; film/music/travel train sources.
- CrossWOZ: THU-CoAI and authors, [official project](https://github.com/thu-coai/CrossWOZ),
  root Apache-2.0 LICENSE; train sources.

The frozen CE input has 92,510 / 46,728 / 21,382 rows respectively. No corpus,
transcript, conversation, historical test example, raw log, Qwen resource, failed
D label, user input or private path is in this bundle. No verification of the
unavailable original AISHELL tgz archive is claimed. Training inputs, character
map, code and weights are distinct rights scopes; this package does not grant
rights to excluded resources.

## Limitations / 限制

Keep the existing `.gram`. The scorer ranks existing candidates and is not a
chatbot, pinyin decoder, `.gram` or APK. Old test was reused for proxy diagnosis,
not a new blind benchmark; real normal/protected production inputs and
end-to-end IME behavior are untested. The full-ranking INT8 acceptance gate failed.
Dynamic activation quantization depends on ordered frontier batches; state reuse
requires matching dependencies and otherwise recomputation. Cache replay cannot
substitute for independent full-group latency. See the exact source commit and
bilingual guides in README.md; no upstream endorsement is implied.
