# 双语 02 数据卡

本机仅下载语料与来源元数据，共 8 个 Parquet 文件，712,960,842 字节。逐项文件名、不可变修订号、原始大小和 SHA-256 见 [sources.json](../configs/sources.json)，原始目录元数据只在本机保留。研究使用保留署名与各自许可信息。原始语料与处理后的文本集留在本机。此版本另附本项目训练的 mix 和 short 权重。对话中的陈述和数学推导没有逐项人工验真。

| 发布方与版本 | 原数据卡许可 | 范围与限制 |
|---|---|---|
| [OpenCSG 中文 SmolTalk](https://huggingface.co/datasets/opencsg/smoltalk-chinese/tree/5edf5d0d7b06794755cf78b274a150a4efe1c9d4) | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) | everyday、information-seeking、advice-seeking、creative-writing、math 五项，合成会话。只取有分数时至少 4 分的记录。创作类另按叙事相关问题筛选，不能保证都是纯故事。 |
| [Hugging Face TB 小模型会话](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk/tree/f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc) | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) | 首个训练分片仅选 smol-magpie-ultra-short，含解释和多轮交流，合成。 |
| [Eldan、Li 的 TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64) | [CDLA Sharing 1.0](https://cdla.dev/sharing-1-0/) | 首个训练分片中按顺序读到保留 38,000 篇，合成英语短故事。 |
| [OpenAI GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866) | [MIT](https://github.com/openai/grade-school-math/blob/master/LICENSE) | 仅 main 训练集，人类编写的小学应用题，去计算标记、替换结尾标签。 |

[旧语料与署名](../../Bilingual-01/Data/SOURCES.md)沿用。少量本轮原创的简短双语示范在 [short.txt](short.txt)，另有明确编程生成的短算式与单词练习。新增文本以合成数据为主，可观测人类回答仍以旧 OASST 留出集为准。没有加载数据提供方的模型，未请求云端生成。多轮问答训练保留前文，只监督当前回答。训练时没有调用查表或检索系统。

整场对话、整篇故事为最小分组。去掉控制字符污染、可疑乱码、代码及网址、过短过长、语言占比不够、重复四步采样八字符片段、相同归一化问题、重复长片段和高频开头。划分先于拆轮和取窗口。对第一问归一化、数字归并后做稳定哈希分区。逐条保留来源和原文件零起行号。对话 1/4 候选分给指令训练，能装入 256 窗口的样例才留作指令，其余用于继续预训练。所有权重共享原分词器。文章回放只来自 01 的训练分区。

跨划分检查范围包括完整分组、长度至少 9 的归一化整轮以及间隔 56 字符和首中尾取样的 56 字符片段。检查了固定测试与开发题各轮的规范化完整字面串。未覆盖任意滑窗、语义近重复、同义改写或跨语言翻译。训练示范和问题可以同主题。测试材料不用于选模。见[清洗计数](../Reports/cleaning.json)、[隔离与指纹](../Reports/data.json)、[指令来源统计](../Reports/curriculum.json)。
