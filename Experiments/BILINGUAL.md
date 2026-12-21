# UMI 双语模型与关系绑定实验

这是早期三轮小模型之后的一条独立实验线。在本地从随机权重训练 GPT，分词器也从项目语料拟合。双语 05 复用自己训练的 02 模型，语言参数保持冻结。终端里的关系提取和浏览器里的自由生成是两种独立测试。

| 实验 | 公开记录 |
|---|---|
| [01 从零训练](Bilingual-01/Reports/results.md) | 31,605,760 个参数，12,288 项 BPE。预训练、监督训练、盲测和资源。 |
| [02 继续训练与遗忘](Bilingual-02/Reports/results.md) | 纯指令、原文回放、短答、关系绑定对照。 |
| [03 姓名与问法](Bilingual-03/Reports/results.md) | 连接方式、受控候选和多种子差异。 |
| [04 原文片段与两步查询](Bilingual-04/Reports/results.md) | 去掉候选名单，检验手工拆问及姓名长度影响。 |
| [05 事件中的两个人](Bilingual-05/Reports/results.md) | 同义改写、主客换向、联合分布消融和冻结后新题。 |

## 只看结果

克隆仓库或从 [v0.2-bilingual-05](https://github.com/pancyyy83-maker/UMI-Base-0.1/releases/tag/v0.2-bilingual-05) 下载源码并解压。在根目录执行以下命令，使用 Python 3.11 或更新版本的标准库即可。

~~~powershell
python verify_bilingual.py
~~~

脚本核对公开文件的摘要，从 134,784 条原始预测及 82,944 条冻结后预测重新算出各组的成对成绩。它不需要下载模型。旧三轮实验仍单独使用根目录的 verify_public.py。

[主要结果](Bilingual-05/Reports/scores.md) · [冻结后复核](Bilingual-05/Fresh/scores.md) · [角色方向错误](Bilingual-05/Reports/directions.md) · [干预实验](Bilingual-05/Reports/diagnostics.md) · [训练曲线](Bilingual-05/Reports/curves.png) · [手写关系题](Bilingual-05/Reports/manual.md) · [真实聊天](Bilingual-05/Reports/chat.md)

## 试用模型

从下表选择需要的附件，放在仓库根目录下的 downloads 目录。脚本检查 ZIP 及每个模型的 SHA-256，并按相对路径恢复。已存在且摘要不同的权重会触发错误，避免误覆盖。三个 ZIP 共 275,583,192 字节。[完整校验记录](BILINGUAL-RELEASE.json)

| 附件 | 内容 | 用途 |
|---|---|---|
| [short](https://github.com/pancyyy83-maker/UMI-Base-0.1/releases/download/v0.2-bilingual-05/umi-bilingual-05-short.zip) | 02 短答模型 | 本机自由聊天，可单独使用 |
| [mix](https://github.com/pancyyy83-maker/UMI-Base-0.1/releases/download/v0.2-bilingual-05/umi-bilingual-05-mix.zip) | 02 混合训练第 500 步权重 | 05 的冻结语言模型 |
| [readers](https://github.com/pancyyy83-maker/UMI-Base-0.1/releases/download/v0.2-bilingual-05/umi-bilingual-05-readers.zip) | 15 个主试验和 12 个补验断点，含优化器与随机状态 | 配合 mix 做关系提取 |

以下命令按 Windows PowerShell 编写。实测环境为 Python 3.13.14、PyTorch 2.9.1+cu128、RTX 5060 Laptop 8 GB。建议新建虚拟环境。只运行聊天时可使用支持 CPU 的 PyTorch、numpy 与 tokenizers。完整的原机依赖版本列在 [requirements.txt](Bilingual-01/requirements.txt)。

~~~powershell
python verify_bilingual.py --assets downloads --restore
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r Experiments/Bilingual-01/requirements.txt
~~~

安装依赖及获取权重后，推理无需联网。以下各项可独立运行。

**自由聊天**需要 short。网页仅监听本机地址，模型的知识、算术、指令遵循和多轮状态都不稳定。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -B Experiments/Bilingual-02/src/chat_local.py --open
~~~

**关系提取**需要 mix、readers 和支持 BF16 的 CUDA 环境。默认运行联合模型的三个种子。输入 /demo 看示例、/trace 查看两个角色、/test 抽一组保留题、/quit 退出。正文限 2 至 6 个短句，每句不超过 14 个汉字或英文词。只允许复制 1 至 3 个字或词。模型不能判断问题是否可答。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -B Experiments/Bilingual-05/src/ask5.py
~~~

**复跑预测**需要 mix 和 readers。下面的脚本直接编码新题正文和问题，让所有 27 个模型重新推理并逐题核对首选答案。同一硬件和版本便于核对微小浮点差异。三个 ZIP 都恢复后还可运行第二条命令验证全部 29 份权重。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -B replay_bilingual.py
python verify_bilingual.py --checkpoints
~~~

## 从固定语言权重重新训练读出模块

需要 mix 和 short。使用独立新目录，避免修改归档。以下第一条命令重新生成数据，执行检查、特征编码和短跑。第二条是完整的 27 组读出训练和评测，默认另建一个新目录。若要接着短跑继续，用第三条命令，把路径换成上一次打印的实验目录。完整运行包括固定情境、仅改变推理的消融、额外信息干预、手写题和新题表格。概览图和研究报告保留为原实验的记录。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -B train_bilingual.py --through-smoke
.\.venv\Scripts\python.exe -X utf8 -B train_bilingual.py
.\.venv\Scripts\python.exe -X utf8 -B train_bilingual.py --resume Experiments/Bilingual-05-repro-YYYYMMDD-HHMMSS
~~~

训练每 288 步保存可恢复断点。可以在正在训练的 Models 或 Joint/Models 对应子目录下创建空文件 pause，请求保存后暂停。重新运行时使用 --resume。生成数据的脚本要求空目录，若在数据生成期间中断请另开目录。使用本机 CUDA，不会申请云算力。

## 版本边界

- Git 保存源码、配置、模型与语料来源说明、主要训练记录和评估证据。05 附带合成题、所有种子的逐条回答、固定测评和未达标的结果。01 至 04 的报告记录当时本机的完整实验，未随本版分发所有中间权重、缓存和训练集。
- [01 数据说明](Bilingual-01/Data/SOURCES.md) 与 [02 数据说明](Bilingual-02/Data/SOURCES.md) 记录文本出处和处理方法。原始及清洗后的第三方语料、机器环境和未发表研究材料不在公开包内。需遵循各来源的许可和署名要求。既有语料的可用性可能变化。
- 当前可以直接复算 05 成绩、重新运行模型并从固定语言权重训练新的关系模块。从头重建 01 和 02 需要按配置另行获得数据。源脚本中的本地全档校验、训练文本重合检查等要求相应原件。公开版以根目录 [公开校验表](../PUBLIC-SHA256.txt) 和 [权重登记](BILINGUAL-RELEASE.json) 为准。Reports 中的历史指纹只标识实验来源。
- 本轮基线比较的是共享同一冻结语言模型的不同读出。额外配对信息和联合分布先验均单列。合成测试中出现的收益无法直接解释为通用语言能力增加。模型仍可能生成错误事实或无意义回答。
