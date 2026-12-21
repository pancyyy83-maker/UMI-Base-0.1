# 文本来源与处理记录

本机实验仅下载文本和数据解析库。各数据文件的仓库、固定版本、相对路径、原始字节数和 SHA-256 在 [sources.json](../configs/sources.json)。出处、变更和署名随本地材料保留。对话模型从本实验自己的语言模型继续学习。

## 自然文本

- Wikimedia Foundation 发布的 2023-11-01 维基百科提取版。中文采用 6 个分片中的第一个，英文采用 Simple English 的单一分片。数据卡列明 CC BY-SA 3.0 和 GFDL，本地按 CC BY-SA 3.0 记录文本来源。作者为各词条历史中的 Wikipedia contributors，逐条文章 URL、编号和标题随 documents 下各划分保留，可以通过词条历史查看贡献者。衍生清洗文本保留相同署名与相同方式共享条件。[Wikimedia 数据卡](https://huggingface.co/datasets/wikimedia/wikipedia) · [CC BY-SA 3.0 原文](https://creativecommons.org/licenses/by-sa/3.0/legalcode.en) · [条款离线摘取](licenses/CC-BY-SA-3.0.txt)
- 去掉尾部参考资料、链接、过短或格式异常的段落，中文以 OpenCC t2s 转为简体。按语言对保留段落做大小写归一后的全文去重。中文每篇最多约 2200 个字符，英文约 5200 个字符。达到中文 7200 万字符预算后停止扫描。英文保留所有达到过滤条件的文章。存在来源、主题和文体偏差。
- 文章按语言和原始编号的稳定哈希分组，验证与测试各约 0.6%。训练集中按步长抽取样本拟合字节级 BPE，汉字先分隔再合并字节。词表有 12,288 项，包含 256 字节和 5 个控制词元。没有沿用旧词表。语料摘要见 [token 清单](tokens/manifest.json)。

## 指令与对话

- OpenAssistant OASST1，2023-04-12 ready messages，Apache 2.0。选择标注为非合成、经过审阅、符合质量和语言筛选的助手回答，中文转简体。过滤删除、个人信息等标记。使用树标识分区。原始消息号由 ref 对应，树编号为 group。[数据卡](https://huggingface.co/datasets/OpenAssistant/oasst1) · [原始许可](licenses/OASST-LICENSE.txt)
- Tatoeba contributors 与 ManyThings.org 于 2026-02-13 整理的中英文句对。原 ZIP 的 cmn.txt 每行带有两条源句的 ID、作者和 CC BY 2.0 France 署名。SFT 的 ref 是原文件从 1 开始的行号。中文转简体，每对双向生成翻译指令。先用共享任一端的句子构造连通组，再按组留出，从筛选结果抽取 6200 对候选。原始 ZIP 的发布地址会更新，复现实验使用本目录中固定指纹的文件。[ManyThings](https://www.manythings.org/anki/) · [Tatoeba](https://tatoeba.org/en/terms_of_use) · [许可原页](https://creativecommons.org/licenses/by/2.0/fr/legalcode.fr) · [离线条款](licenses/CC-BY-2.0-FR.txt)
- SmallDoge / SmallTalks 的 everyday-conversations-zh、everyday-conversations-en 两组。原始 HuggingFaceTB Everyday Conversations 由 Llama 3.1 生成，SmallTalks 提供清洗及翻译版本。原子集与译制声明均为 Apache 2.0。此项是公开的合成文本。训练只用官方 train，测试文件 119 组配对对话按原始行号奇偶分作 val 和 test。去除开首短问候，按上下文取回答并裁去放不下的最旧对话轮次。[SmallTalks](https://huggingface.co/datasets/SmallDoge/SmallTalks) · [原数据及合成说明](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k) · [Apache 2.0](licenses/Apache-2.0.txt)
- written、practice 为本轮编写的固定例句和程序化组合练习。包含自我介绍、常识、问候、数字抄写、名字、角色、位置和多轮记忆。输入问题从未作为运行时问答库。模板拟合和全文命中单列，不能外推到开放能力。[例句](lessons.tsv) · [构造代码](../src/lessons.py) · [样本数和抽样权重汇总](sft/manifest.json)

原始文章和 SFT 样本保留在本机。精确重复检查不覆盖同义改写、跨语言的语义重复以及两类文本中可能相同的事实。每组对话另记问题及实际生成回答与训练文本的重合。
