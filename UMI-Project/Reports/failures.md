# 失败原句与配对预测

固定取全量候选、训练种子 17 的新名字＋新句法象限。下面每类从两成员给出相同预测的反事实对中取 ID 排序第一对。故事与三类概率完全对应同一冻结权重。所有成功和失败均保存在逐世界文件中。

## 宾语强调

配对 ID `378be5efbe2d6e1406f85ebfa44f0d18`。

> The one Vuxel did not help was Juvem. The one Juvem helped was Vuxel.

问题 `Did Vuxel help Juvem?` 金答案 **no**，模型答 **yes**。yes / no / unknown 概率为 0.363 / 0.363 / 0.274。

> The one Juvem did not help was Vuxel. The one Vuxel helped was Juvem.

问题 `Did Vuxel help Juvem?` 金答案 **yes**，模型答 **yes**。yes / no / unknown 概率为 0.363 / 0.363 / 0.274。

同对中一篇的关系读回如下。

| 来源 | 事件 1（施事，关系，受事，极性） | 事件 2 |
|---|---|---|
| 金结构 | Juvem, help, Vuxel, negative | Vuxel, help, Juvem, positive |
| 模型 | Juvem, help, Juvem, positive | Juvem, help, Juvem, negative |

## 关系从句

配对 ID `0a4247cce09ccc6fcab7b38f4e971031`。

> Zuvek, whom Riyzu helped, saw that Riyzu did not help Qirvo.

问题 `Did Riyzu help Zuvek?` 金答案 **yes**，模型答 **yes**。yes / no / unknown 概率为 0.363 / 0.363 / 0.274。

> Qirvo, whom Riyzu helped, saw that Riyzu did not help Zuvek.

问题 `Did Riyzu help Zuvek?` 金答案 **no**，模型答 **yes**。yes / no / unknown 概率为 0.367 / 0.356 / 0.277。

同对中一篇的关系读回如下。

| 来源 | 事件 1（施事，关系，受事，极性） | 事件 2 |
|---|---|---|
| 金结构 | Riyzu, help, Zuvek, positive | Riyzu, help, Qirvo, negative |
| 模型 | Fuvor, help, Fuvor, negative | Fuvor, help, Fuvor, negative |

## 词义变化

配对 ID `057ccf4db3da5e2fe66b50772bb8a14f`。

> Where help was dax and call mip, now call is dax and help mip. Zuvek did dax Yivuk. Zuvek did not mip Yivuk.

问题 `Did Zuvek call Yivuk?` 金答案 **yes**，模型答 **no**。yes / no / unknown 概率为 0.362 / 0.373 / 0.265。

> Where call was dax and help mip, now help is dax and call mip. Zuvek did dax Yivuk. Zuvek did not mip Yivuk.

问题 `Did Zuvek call Yivuk?` 金答案 **no**，模型答 **no**。yes / no / unknown 概率为 0.362 / 0.373 / 0.265。

同对中一篇的关系读回如下。

| 来源 | 事件 1（施事，关系，受事，极性） | 事件 2 |
|---|---|---|
| 金结构 | Zuvek, help, Yivuk, positive | Zuvek, call, Yivuk, negative |
| 模型 | Yivuk, call, Vezun, negative | Yivuk, call, Yivuk, negative |

## 不可判定

配对 ID `279fe7e476db116a21f24ec85c9cafd8`。

> All the note says is that Fuvor did not help Wovek. The rest is unknown.

问题 `Did Fuvor help Wovek?` 金答案 **no**，模型答 **yes**。yes / no / unknown 概率为 0.366 / 0.366 / 0.268。

> All the note says is that Wovek did not help Fuvor. The rest is unknown.

问题 `Did Fuvor help Wovek?` 金答案 **unknown**，模型答 **yes**。yes / no / unknown 概率为 0.363 / 0.363 / 0.274。

同对中一篇的关系读回如下。

| 来源 | 事件 1（施事，关系，受事，极性） | 事件 2 |
|---|---|---|
| 金结构 | Fuvor, help, Wovek, negative | 无 |
| 模型 | Kexun, help, Kexun, negative | Kexun, help, Kexun, negative |

[全部 640 篇的预测结构、真实结构和答案概率](../Experiments/evaluation/candidate-full-s17/worlds.jsonl.gz)与[失败分类样例](../Experiments/evaluation/candidate-full-s17/failures.jsonl)可用于复核。
