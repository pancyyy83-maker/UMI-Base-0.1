# UMI-Base-0.1 第二轮

本轮从随机权重训练小型 GPT，检验单事件施事、受事和姓名查表。三个种子分别达到 90/100 对换位题后，方案才启动 UMI 架构迁移比较。每一道换位题有两句话，每句话的两个角色都须正确。

- [实验报告](Reports/round2.md) · [逐种子指标](Reports/factorial.csv) · [资源](Reports/resources.json) · [续写](Reports/generation.json) · [独立核验](Reports/verification.json)
- [预先确定的分支与判据](Experiments/protocol.md) · [配置](configs/round2.json) · [文件冻结记录和硬件](Experiments/freeze.json)
- [语料与结构标签](Data/schema.md) · [实际数据与来源指纹](Data/manifest.json) · [自然文本来源](Data/base-source.json) · [授权文本](Data/Project-Gutenberg-License.md)
- [训练](src/train_binding.py) · [普通 GPT](src/architecture/network.py) · [候选与消融](src/architecture/candidate.py) · [盲测评分](src/binding_eval.py)

## GitHub 公开版

本轮的最终权重和含优化器的恢复点同在 `umi-round2-checkpoints.zip`。下载该 ZIP 到 `downloads` 文件夹，从仓库根目录运行 `python verify_public.py --assets ./downloads --restore` 可核验并恢复本轮文件，然后可以运行下文的推理示例。单独运行 `python verify_public.py` 可核对公开文件和盲测分数。三轮全部解包后，可用 `python verify_public.py --checkpoints` 核验全部模型和恢复点。[下载本轮 ZIP](https://github.com/pancyyy83-maker/UMI-Base-0.1/releases/download/v0.1-research/umi-round2-checkpoints.zip) · [公开版校验](../../../verify_public.py)

公开副本将 `Experiments/freeze.json` 和 `Reports/resources.json` 中的个人解释器路径写作 `python`。本目录的 `MANIFEST.sha256` 及既有权重、训练和评分凭据保留原始封存摘要。原冻结记录的 SHA-256 为 `ffa53899cb77e26498906e939644ded0bb3534e29ad83d15fd132340b7d03a09`，公开冻结记录的 SHA-256 为 `9a1fe3766cd4b7713c3784bd7c1f95be865b3a069743be08aaa7965243e7ab6b`。

原始恢复点以原冻结记录的逐字节摘要标识训练批次。在独立空目录按下文重训时，新优化器状态和训练凭据将使用公开冻结记录的摘要。使用已发布的最终权重做推理可直接运行下方示例。

## 复现

在该项目根目录运行命令。该机使用 Python 3.13.14、PyTorch 2.9.1+cu128、tokenizers 0.23.3、NumPy 2.5.4 和 psutil 7.2.2。以下 `python` 代表该解释器。若要从零独立重训，可另复制本项目中的 `src`、`Data`、`configs` 和 `Experiments/protocol.md`、`Experiments/freeze.json` 到一个新的空目录并保持结构。保留训练数据即可复现。按第一轮原始数据重造数据集时，`make_data.py --prior` 可指定第一轮完整发行目录。

为同时复核历史依赖，请在同一顶层目录中保留第一轮的 `UMI-Project` 和本轮的 `Experiments/round2/UMI-Project`。完整的 `verify_round2.py` 会对第一轮发行清单、原始训练材料和本轮副本分别验算。已有的第二轮权重可直接用本项目内的模型代码与词表生成。

```powershell
python -X utf8 -B src/check_batches.py
python -X utf8 -B src/test_binding_eval.py
python -X utf8 -B src/freeze_round.py
python -X utf8 -B src/train_binding.py gpt
python -X utf8 -B src/run_evaluations.py gate
python -X utf8 -B src/decide.py
```

读取 `Experiments/gate-decision.json`。若 `passing_recipe` 有值，依次执行 `src/train_binding.py transfer`、`src/run_evaluations.py transfer`。若 `probe_recipe` 有值，对该设置的三个 GPT 分别执行 `src/name_probe.py --checkpoint Models/<运行名>.pt`。若 `lookup_diagnostic` 为真，依次执行 `src/train_binding.py lookup-only`、`src/run_evaluations.py lookup-only`、`src/audit_lookup.py`。

```powershell
python -X utf8 -B src/generate.py --fixed-samples
python -X utf8 -B src/analyze_round.py aggregate
python -X utf8 -B src/resources.py
python -X utf8 -B src/verify_round2.py
python -X utf8 -B src/generate.py --checkpoint Models/gpt-full-w32-s17.pt --prompt 'When the door opened,' --tokens 48
```

每个运行的单步训练记录保存在 `Logs`；`Experiments/runs` 含实际配置、验证曲线、耗时、训练指纹和含优化器的恢复点，`Models` 含可独立生成的最终权重。重复调用在相同冻结版本上续跑或核验已有结果。盲测预测先封存，再按题目 ID 与评分键对齐，输出在 `Experiments/gate` 及实际触发的分支下。GPU 上的浮点内核受框架、驱动和硬件影响；发行的权重和盲预测可用来复核已报告的确切结果。

本轮沿用第一轮项目自己的 GPT、两种槽位架构、模型构造入口和交付文件校验程序。数据生成、训练与评测使用本轮实现。历史封存副本可用 `python -B src/package_checksums.py verify` 与本轮原始文件清单逐项核对。
