# UMI-Base-0.1 第三轮

从随机权重研究“四个名字中选哪一个”。先训练不含故事的姓名查表，再按封存门槛决定是否加入单事件与陌生句法。主任务是从演员表输出一个编号。[实验报告](Reports/round3.md) · [冻结方案](Experiments/protocol.md) · [数据与题目](Data/schema.md) · [训练配置](configs/round3.json)

## GitHub 公开版

本轮的最终权重和含优化器的恢复点同在 `umi-round3-checkpoints.zip`。下载该 ZIP 到 `downloads` 文件夹，从仓库根目录运行 `python verify_public.py --assets ./downloads --restore` 可核验并恢复本轮文件，然后可以运行下文的推理示例。单独运行 `python verify_public.py` 可核对公开文件和盲测分数。三轮全部解包后，可用 `python verify_public.py --checkpoints` 核验全部模型和恢复点。[下载本轮 ZIP](https://github.com/pancyyy83-maker/UMI-Base-0.1/releases/download/v0.1-research/umi-round3-checkpoints.zip) · [公开版校验](../../../verify_public.py)

公开副本将 `Experiments/freeze.json` 和 `Reports/resources.json` 中的个人解释器路径写作 `python`。本目录的 `MANIFEST.sha256` 及既有权重、训练和评分凭据保留原始封存摘要。原冻结记录的 SHA-256 为 `72e805a83c8f09365382a148af16d4fe07025b51f5fe9bad726d64422a5a0145`，公开冻结记录的 SHA-256 为 `2db859ded670589726f80967efbdb6026780981178041373b4bf84bbfc96d7bf`。

原始恢复点以原冻结记录的逐字节摘要标识训练批次。在独立空目录按下文重训时，新优化器状态和训练凭据将使用公开冻结记录的摘要。使用已发布的最终权重做推理可直接运行下方示例。

## 在本机提问

在本目录运行。沿用检测记录中的 Windows Python 环境，以下 `python` 代表该解释器。题面用四个单 BPE 名字及各自的不同编号。下例使用数据清单中的本轮训练姓名。

```powershell
python -X utf8 -B src/ask.py --checkpoint Models/lookup-content-s17.pt --cast '2 Rosa, 0 Bea, 3 Finn, 1 Lea' --question 'Number of Bea?'
```

若本轮已进入单事件训练，可选用对应事件权重加上 `--story 'Finn helped Lea.' --question 'First patient?'`。输出包括四个编号的概率。普通数字生成与四数字模型另给全词表首选以及合法数字总概率。内容与位置读出只定义四个选项。这批权重的训练目标是受控任务，通用续写的代码与经过自然语料训练的权重见前两轮。

## 重做实验

同一顶层目录下保留第一轮 `UMI-Project`、第二轮 `Experiments/round2/UMI-Project` 与本轮 `Experiments/round3/UMI-Project`。冻结记录包含硬件、实际 Python 和库版本，以及各阶段的数据、代码指纹。训练本身只需要第三轮包内的数据和配置。原始语料重新生成及跨轮历史复核会读取前两轮发行包。

```powershell
python -X utf8 -B src/make_data.py --verify
python -X utf8 -B src/test_inputs.py
python -X utf8 -B src/test_readouts.py
python -X utf8 -B src/test_score.py
python -X utf8 -B src/freeze.py
python -X utf8 -B src/train.py lookup
python -X utf8 -B src/predict.py lookup
python -X utf8 -B src/score_round.py lookup
```

当 `Experiments/lookup-decision.json` 的 `passing_arms` 非空时，依次执行 `src/train.py event`、`src/predict.py event`、`src/score_round.py event`。当同一读出同时通过查表和事件门槛时，执行 `src/predict.py transfer`、`src/score_round.py transfer`，复用事件终点权重。否则可以直接运行相应的评分命令登记未触发状态。运行 `src/resources.py aggregate` 与 `src/verify_round3.py` 汇总开销和复核结果。用 `src/plot_results.py` 可以从各阶段原始 CSV 重新生成报告插图。

事后误差统计入口是 `src/diagnose.py`。熟名主动句已评分时，`src/inspect_mentions.py` 可在 CPU 上重放三个内容匹配模型，检验给定正确姓名位置或改用严格姓名比较的影响。原始测分和这项额外监督诊断分别保存在 [事件成绩](Reports/event-scores.csv) 和 [正确词位置干预](Reports/mention-diagnostic.json)。

每个训练权重与含 AdamW 的恢复点分别在 `Models` 和 `Experiments/runs`。同一配置重复调用支持断点恢复。全新重训可在另一处保持上述目录结构，复制本轮的 `src`、`Data`、`configs`、`Experiments/protocol.md` 及 `Experiments/freeze.json`。更新前后浮点输出可能随硬件、驱动、库和并行内核变化。原版权重、盲测概率和分子分母均保留。历史封存副本可用 `src/package_checksums.py verify` 与本轮原始文件清单逐项核对。

本轮沿用首轮项目自己的 GPT 骨干、所训练的分词器和发行校验程序。训练未加载历史语言模型权重。新增读出、题库、训练与评分代码分别在 [读出](src/readouts.py)、[题库生成](src/make_data.py)、[训练](src/train.py)、[盲预测](src/predict.py) 和 [独立评分](src/score_round.py)。
