# UMI-Base-0.1

这是一轮本地随机初始化语言模型实验。研究结论、历史原件的证据边界和逐项资源分别见[本轮报告](Reports/round1.md)、[历史索引](Reports/history.md)及[硬件实测](Reports/hardware.md)。模型和训练规格见[预定方案](Experiments/round1/protocol.md)。

## 用已有权重续写

命令从本目录运行，使用安装了 requirements.txt 所列依赖的 Python。已有权重与恢复点的下载、解包说明见[仓库首页](../README.md)。放到对应路径后可直接使用。

```sh
python -B src/generate.py --checkpoint Models/candidate-full-s17.pt --prompt "Alice looked through the little door and" --tokens 64 --seed 631
python -B src/generate.py --checkpoint Models/gpt-full-s17.pt --prompt "The old woman opened" --next
```

`--next` 返回词表上的下一个 token 概率，`--temperature 0` 执行贪心续写，`--device cpu` 支持在 CPU 上读回已有权重。全部模型共用随包词表。

示例权重为 `Models/gpt-full-s17.pt`、`Models/candidate-full-s17.pt` 和 `Models/ablation-full-s17.pt`。对应的训练记录可直接查看。[候选模型训练日志](Logs/candidate-full-s17.jsonl)

## 文件位置

| 路径 | 内容 |
|---|---|
| `Research/` | 历史归档的递归 SHA-256 清单和 ZIP 检查记录。历史原件另存 |
| `Data/` | 公开英文原著、来源与许可、章节切分、受控文本、盲测输入、独立评分键、分词器及 token 流 |
| `configs/` | 固定训练预算、种子、模型与续写提示 |
| `src/` | 数据准备、因果语言模型、训练、加载生成、盲推理、评分、报告与验证程序 |
| `Models/` | 每次独立运行的可重新加载权重 |
| `Experiments/runs/` | 配置、初末权重摘要、训练与验证统计、包含优化器的原子恢复点 |
| `Logs/` | 每步损失、批次摘要、计时和 NVIDIA 设备遥测 |
| `Experiments/evaluation/` | 每个检查点的盲预测、逐世界评分、四象限与现象分解、自然文本测试和全部续写 |
| `Reports/` | 中文结论、研究史、比较、资源和复核结果 |

## 重跑和恢复

已有的 `Data` 包含冻结输入，可离线重训。要独立重跑，复制本项目的 `src`、`configs`、`Data` 和 `Experiments/round1/protocol.md` 到一个新的项目根目录并保留相对层级。命令应从该根目录运行。每次训练从随机参数初始化；同一次运行如果已有有效的 `resume.pt`，脚本从最近的完整检查点恢复。已完成的运行检查数据、源码配置与权重摘要后跳过。CUDA 内核与不同硬件/驱动之间可能存在舍入差异。

```sh
python -B src/check_causality.py gpt
python -B src/train.py pilot
python -B src/check_causality.py candidate ablation
python -B src/train.py matrix
python -B src/evaluate.py
python -B src/score_structure.py --oracle --key Data/panel/key.jsonl --out Experiments/evaluation/oracle
```

要给目录中的所有盲预测打分，可从同一目录启动 Python，运行以下代码。

```python
from pathlib import Path
import subprocess
import sys

for predictions in sorted(Path("Experiments/evaluation").glob("*/blind.jsonl.gz")):
    subprocess.run([
        sys.executable, "-B", "src/score_structure.py",
        "--pred", str(predictions), "--key", "Data/panel/key.jsonl",
        "--out", str(predictions.parent),
    ], check=True)
```

GPT 基线的原始先导实验在添加候选模块之前完成。首轮正式矩阵使用定版模型代码。训练器使用 GPU，不会自动转移到云服务。保存到 `Models` 的权重采用 PyTorch 的 `weights_only=True` 读取格式；`resume.pt` 同时保存优化器、验证和批次记录。受控数据包含模拟答案和字段监督；调用生成器真值的 Oracle 单列。

## 重建数据和结果附件

随包三本书保留原字节。受控发布专用随机种子在 `Data/panel/manifest.json`，复现同一批面板时保留此文件。下列命令可从冻结输入重建数据、运行离线评分后的汇总和打包校验。`verify_round.py` 对原发布包使用 `freeze.json`，在独立重训目录中可复制该文件复核固定输入与训练源码，再对新权重执行同样的检查。

```sh
python -B src/worlds.py
python -B src/worlds.py --verify-only
python -B src/prepare_text.py
python -B src/compare.py self-test
python -B src/compare.py aggregate
python -B src/evidence_tables.py
python -B src/plot_round.py
python -B src/precision_audit.py
python -B src/verify_round.py
```

`compare.py` 输出[18 次运行表](Reports/results.csv)与[逐种子配对区间](Reports/comparison.json)。`precision_audit.py` 复核 BF16 并列对最难象限成绩的影响，保留原始正式结果。可查看[失败原句](Reports/failures.md)、[生成样例](Reports/generations.md)及[全部结构单元](Reports/structure-cells.csv)。

持有历史归档时，可在复核命令末尾追加 `--archive ARCHIVE_ROOT`，将 `ARCHIVE_ROOT` 换成自己的原件目录。GPU 续写复核需要相容的 CUDA 环境以及已解包的模型和恢复点。

`MANIFEST.sha256` 保留第一轮原始交付的 SHA-256，包含单独分发的权重、恢复点以及公开时已隐去本机路径的记录。原始完整包使用 `python -B src/package_checksums.py verify` 逐文件核对。公开副本的校验方法见[仓库首页](../README.md)。
