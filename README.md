# UMI-Base-0.1

UMI（Unified Mathematical Intelligence）研究语言模型如何从原文中学习实体和关系。本仓库保留成功和失败的实验、预设判据及可复算结果。

## 双语实验 01–05 · v0.2-bilingual-05

[试用和复现](Experiments/BILINGUAL.md) · [模型附件](https://github.com/pancyyy83-maker/UMI-Base-0.1/releases/tag/v0.2-bilingual-05) · [真实对话](Experiments/Bilingual-05/Reports/chat.md) · [实验报告](Experiments/Bilingual-05/Reports/results.md) · [新题逐种子成绩](Experiments/Bilingual-05/Fresh/scores.md)

在一台 RTX 5060 Laptop 上，从随机初始化训练 31,605,760 参数的中英文 GPT。双语 05 固定该模型，训练了 27 个小型关系读出模块。对同一情境给出两个关系方向相反的版本，要求所有问法都答对。主试验中，配对训练和普通数据增强的六答全对率均为零。

补验把两个角色放在同一个概率分布里，限制它们占用相同的文字位置。在另行生成的 256 个同类新情境上，普通增强的四答全对率为 24.87%，两种配对约束合用为 69.40%。加入主语强调句后分别为 1.30% 和 8.98%。**尚未达到晋级要求。** 关系模块只提取原文片段，聊天仍由独立语言模型生成，简单算术和多轮问答仍经常出错。

![三个种子的冻结复核](Experiments/Bilingual-05/Reports/overview.png)

仅复算公开的双语预测可在仓库根目录运行 `python verify_bilingual.py`，只需 Python 3.11 或更高版本的标准库。聊天与关系提取所需的权重包分别列在[双语实验说明](Experiments/BILINGUAL.md)。

## 早期三轮实验 · v0.1-research

下表是早期三轮本地实验的源码、数据、训练日志、盲测结果和可重载权重。模型从随机初始化开始，在 Windows 11 的 RTX 5060 Laptop GPU 上训练。三轮实验都保留了失败的种子、消融和预先规定的晋级门槛。

| 实验 | 问题和结果 |
|---|---|
| [第一轮 · 语言模型基线](UMI-Project/Reports/round1.md) | 约 114 万参数。比较 GPT、按内容写入记忆槽的候选和位置消融。三者都能续写；候选在自然文本测试和完整结构恢复上没有建立稳定优势。 |
| [第二轮 · 单事件与姓名查表](Experiments/round2/UMI-Project/Reports/round2.md) | 4 种普通 GPT 设置、3 个种子，主客体对换均为 0/100 对四项全对。直接给出姓名查编号为 47–52/200。 |
| [第三轮 · 候选姓名匹配](Experiments/round3/UMI-Project/Reports/round3.md) | 内容匹配读出在三个种子上均查对 200/200；给同一批题重排表项或更换编号也全部正确。熟悉主动句的角色对换为 100/100、0/100、100/100，陌生句法迁移按门槛未启动。 |

第三轮匹配读出使用题面中公开的四人候选边界和编号映射，训练只提供每题一个终端数字。失败种子能查到全部姓名，却在 200 句话中有 193 次把施事和受事都指向同一人。事后额外指定正确词位置，冻结模型可答对 96/100 对；该值单列为诊断成绩。现有数据支持熟名查表这一受控任务的改善，通用语言学习、节省训练数据和陌生句法迁移仍待验证。[第三轮逐种子原始表](Experiments/round3/UMI-Project/Reports/event-scores.csv) · [额外监督诊断](Experiments/round3/UMI-Project/Reports/mention-diagnostic.json)

## 早期三轮的验证与运行

克隆仓库后，在仓库根目录运行以下命令。核验公开文件和盲测判分只需要 Python 3.11 或更新版本的标准库。训练和生成所用的 PyTorch 环境另列在依赖文件中。

```powershell
python verify_public.py
```

模型权重与含优化器的恢复点按轮提供，各 ZIP 都从本仓库根目录展开。只试第三轮可只下载第三轮 ZIP，提前把下载文件放进同一个本地文件夹。[第一轮权重](https://github.com/pancyyy83-maker/UMI-Base-0.1/releases/download/v0.1-research/umi-round1-checkpoints.zip) · [第二轮权重](https://github.com/pancyyy83-maker/UMI-Base-0.1/releases/download/v0.1-research/umi-round2-checkpoints.zip) · [第三轮权重](https://github.com/pancyyy83-maker/UMI-Base-0.1/releases/download/v0.1-research/umi-round3-checkpoints.zip)

```powershell
python verify_public.py --assets ./downloads --restore
python -m pip install -r UMI-Project/requirements.txt
python Experiments/round3/UMI-Project/src/ask.py --device cpu --checkpoint Experiments/round3/UMI-Project/Models/lookup-content-s17.pt --cast '2 Rosa, 0 Bea, 3 Finn, 1 Lea' --question 'Number of Bea?'
```

示例的正确编号是 **0**。阅读各轮复现说明可以从头训练、重算统计，或用第一轮语言模型进行自由续写。[第一轮](UMI-Project/README.md) · [第二轮](Experiments/round2/UMI-Project/README.md) · [第三轮](Experiments/round3/UMI-Project/README.md)

## 早期三轮的公开范围与校验

- 数据、代码、学习曲线、评分明细和资源统计随 Git 提供；体积较大的 PyTorch 文件随同标签的 [GitHub Release](https://github.com/pancyyy83-maker/UMI-Base-0.1/releases/tag/v0.1-research) 分发。只下载一轮的 ZIP 也能校验和恢复该轮。下载三轮并恢复后，可用 `python verify_public.py --checkpoints` 完整核验。
- 发布版去除了私人 Windows 用户目录和机器专用的绝对位置。各轮原始 `MANIFEST.sha256` 和冻结事件的指纹保留作实验来源记录；根目录公开校验表覆盖实际发布的字节。公开元数据与原件的逐文件对应，以及各轮 ZIP 的 SHA-256，见 [发布清单](PUBLICATION.json)。
- 历史研究的机制状态、反例及证据范围见[历史研究索引](UMI-Project/Reports/history.md)。这次公开的是三轮语言模型实验，早期未发表的报告原件仍由研究者保管。
- 英文自然文本及其原始来源、适用地区和许可说明随数据保留。[语料来源与划分](UMI-Project/Data/SOURCES.md) · [Project Gutenberg 许可](UMI-Project/Data/Project-Gutenberg-License.md)
