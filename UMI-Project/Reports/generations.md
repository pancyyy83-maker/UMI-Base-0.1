# 英文自由续写与下一 token 预测

展示预设的第一个提示，三个全量模型均取训练种子 17。每个模型对四个提示都做贪心和抽样，全部 18 次运行合计 144 条续写。抽样温度 0.85、top-k 40、最长 64 个新 token，遇 EOS 停止。以下文本原样保留拼写、断行和未完词。

## GPT

输入 `Alice looked through the little door and`。

贪心，64 个新 token。

```text
 the Scarecrow, and the
sed the Scarecrow was a little bock, and the
sed the Scarecrow, and the Scarecrow, and the Scarecrow
sed the Scarecrow, and the Scarecrow was a bock, and the
shock, and the Scarecrow.


“I
```

固定种子抽样，64 个新 token。

```text
 a little strudle
the dutting his face and rid blses and the Red.

Con’trys dalt low all the barted in the rrodden, and the great crohoice and as he s
```

同一提示的下一 token 前五项为 `' the'` 8.79%、`'\n'` 6.84%、`' she'` 4.15%、`' f'` 2.44%、`' he'` 2.29%。

[该权重的八条自由续写与逐 token ID](../Experiments/evaluation/gpt-full-s17/generations.json)

## UMI 候选

输入 `Alice looked through the little door and`。

贪心，64 个新 token。

```text
 the
deed to the wind, and the
the set, and the trying the
the set, and the travely, and the
the wind the trying the bltle, and the
the barkes, and the bl
```

固定种子抽样，64 个新 token。

```text

ceared him at the pleaseed at a
aesinged for a feets and Alice.

“and it,” said, and then.”

“I wind him. Then’test, as they had brone: “Nogall it
```

同一提示的下一 token 前五项为 `' the'` 9.72%、`'\n'` 6.08%、`' she'` 3.69%、`' he'` 2.31%、`' f'` 2.10%。

[该权重的八条自由续写与逐 token ID](../Experiments/evaluation/candidate-full-s17/generations.json)

## 位置消融

输入 `Alice looked through the little door and`。

贪心，64 个新 token。

```text
 the wood, and the
weeeed to the
the set, and the wind the wapped the
the surtrying on the Wicked Witch, and the
we, and the Scarecrow, and the Scarecrow, and the Scarecrow, and the
w
```

固定种子抽样，64 个新 token。

```text
 the
uehts, “No—h’sheag
the rahlves, as he will think, for I couldn’t turedled him, I can be a les the Lion, and
was a fekes!”
itter
```

同一提示的下一 token 前五项为 `' the'` 10.28%、`' she'` 4.42%、`'\n'` 3.78%、`' he'` 2.44%、`' f'` 1.79%。

[该权重的八条自由续写与逐 token ID](../Experiments/evaluation/ablation-full-s17/generations.json)

## 全部模型的生成统计

每个数是全量档三个种子、各四个提示的算术均值。二元组多样率为不同二元组数除以二元组总数；四元组重复率为 1 减四元组多样率。它们衡量重复，语法、连贯性和事实一致性需结合原文另看。

| 模型 | 解码 | 平均新 token | 二元组多样率 | 四元组重复率 |
|---|---|---:|---:|---:|
| GPT | 贪心 | 64.0 | 47.49% | 34.43% |
| GPT | 抽样 | 64.0 | 96.69% | 0.00% |
| UMI 候选 | 贪心 | 64.0 | 47.49% | 33.33% |
| UMI 候选 | 抽样 | 64.0 | 95.11% | 0.14% |
| 位置消融 | 贪心 | 64.0 | 45.50% | 34.70% |
| 位置消融 | 抽样 | 64.0 | 96.56% | 0.41% |
