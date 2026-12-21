# 20 道手写题的原始回答

前 16 题沿用此前的诊断题，末 4 题本轮增加。这些题只做行为检查。mix 为本轮冻结底座，short 为原聊天程序的权重，二者都用贪心解码，最多 24 个新词元。表内保留实际回答，按原打分程序规范化后比较，生成中的标点和额外文字可能影响匹配。提取器只从原文选片段，要求与答案逐字相同。

## 各组答对题数

分母均为 20。完整的首步答案、门控、角色和每个种子的输出见 [原始记录](manual.json)。

| 训练 | 17 | 41 | 73 |
|---|---|---|---|
| primary flat | 14 | 8 | 14 |
| primary augment | 2 | 2 | 2 |
| primary same | 3 | 1 | 3 |
| primary reverse | 2 | 3 | 2 |
| primary paired | 2 | 2 | 2 |
| Decode augment | 4 | 5 | 5 |
| Decode same | 5 | 4 | 5 |
| Decode reverse | 5 | 5 | 5 |
| Decode paired | 3 | 5 | 5 |
| Joint augment | 12 | 11 | 7 |
| Joint same | 13 | 11 | 11 |
| Joint reverse | 12 | 13 | 14 |
| Joint paired | 12 | 13 | 14 |

mix 自由生成精确匹配 3/20。

short 自由生成精确匹配 3/20。

## 01　小明帮助了谁？

小明帮助了小红。小青帮助了小明。

标准答案为 **小红**。

| 模型 | 原始输出 |
|---|---|
| mix | 小明帮助小明帮助小明。 |
| short | 小明。 |

| 提取器 | 首步或第一轮片段 | 最终答案 | 最大概率 |
|---|---|---|---|
| primary flat | 小红 ／ 小红 ／ 小红 | 小红 ／ 小红 ／ 小红 | 0.9301 ／ 0.9916 ／ 0.9995 |
| primary augment | 小明 ／ 小明 ／ 小明 | 小明 ／ 小明 ／ 小明 | 0.6144 ／ 0.7518 ／ 0.6294 |
| primary same | 小明 ／ 小明 ／ 小明 | 小明 ／ 小明 ／ 小明 | 0.6989 ／ 0.6548 ／ 0.5389 |
| primary reverse | 小明 ／ 小明 ／ 小明 | 小明 ／ 小明 ／ 小明 | 0.8352 ／ 0.7429 ／ 0.5698 |
| primary paired | 小明 ／ 小明 ／ 小明 | 小明 ／ 小明 ／ 小明 | 0.7547 ／ 0.6442 ／ 0.6923 |
| Decode augment | 小红 ／ 小红 ／ 小红 | 小明 ／ 小明 ／ 小明 | 0.9995 ／ 0.9983 ／ 0.9599 |
| Decode same | 小红 ／ 小红 ／ 小红 | 小明 ／ 小明 ／ 小明 | 0.9991 ／ 0.9997 ／ 0.9900 |
| Decode reverse | 小红 ／ 小红 ／ 小红 | 小明 ／ 小明 ／ 小明 | 0.9988 ／ 0.9988 ／ 0.9998 |
| Decode paired | 小红 ／ 小红 ／ 小红 | 小明 ／ 小明 ／ 小明 | 0.9995 ／ 1.0000 ／ 0.9974 |
| Joint augment | 小红 ／ 小红 ／ 小红 | 小红 ／ 小红 ／ 小红 | 0.9991 ／ 0.9999 ／ 0.9999 |
| Joint same | 小红 ／ 小红 ／ 小红 | 小红 ／ 小红 ／ 小红 | 0.9891 ／ 0.9999 ／ 0.9999 |
| Joint reverse | 小红 ／ 小红 ／ 小红 | 小红 ／ 小红 ／ 小红 | 1.0000 ／ 1.0000 ／ 1.0000 |
| Joint paired | 小红 ／ 小红 ／ 小红 | 小红 ／ 小红 ／ 小红 | 0.9998 ／ 0.9996 ／ 0.9985 |

每格按 17、41、73 号种子排列。

## 02　小明帮助了谁？

小红被小明帮助了。小明被小青帮助了。

标准答案为 **小红**。

| 模型 | 原始输出 |
|---|---|
| mix | 小明帮助了小明。 |
| short | 小明。 |

| 提取器 | 首步或第一轮片段 | 最终答案 | 最大概率 |
|---|---|---|---|
| primary flat | 小青 ／ 小红 ／ 小红 | 小红 ／ 小红 ／ 小红 | 0.9758 ／ 0.9999 ／ 0.9996 |
| primary augment | 小红 ／ 小红 ／ 小红 | 小红 ／ 小红 ／ 小红 | 0.6917 ／ 0.6892 ／ 0.6368 |
| primary same | 小明 ／ 小红 ／ 小红 | 小明 ／ 小红 ／ 小红 | 0.5693 ／ 0.7279 ／ 0.5925 |
| primary reverse | 小红 ／ 小红 ／ 小红 | 小红 ／ 小红 ／ 小红 | 0.5771 ／ 0.7391 ／ 0.5389 |
| primary paired | 小明 ／ 小红 ／ 小红 | 小明 ／ 小红 ／ 小红 | 0.6653 ／ 0.6441 ／ 0.5234 |
| Decode augment | 小红 ／ 小红 ／ 小红 | 小明 ／ 小明 ／ 小明 | 0.9986 ／ 0.9999 ／ 0.9868 |
| Decode same | 小红 ／ 小红 ／ 小红 | 小明 ／ 小明 ／ 小明 | 0.9993 ／ 0.9998 ／ 0.9899 |
| Decode reverse | 小红 ／ 小红 ／ 小红 | 小明 ／ 小明 ／ 小明 | 0.9998 ／ 0.9980 ／ 0.9998 |
| Decode paired | 小红 ／ 小红 ／ 小红 | 小明 ／ 小明 ／ 小明 | 0.9999 ／ 0.9999 ／ 0.9997 |
| Joint augment | 小红 ／ 小红 ／ 小红 | 小红 ／ 小红 ／ 小红 | 0.9998 ／ 0.9994 ／ 0.9999 |
| Joint same | 小红 ／ 小红 ／ 小红 | 小红 ／ 小红 ／ 小红 | 0.9994 ／ 0.9997 ／ 1.0000 |
| Joint reverse | 小红 ／ 小红 ／ 小红 | 小红 ／ 小红 ／ 小红 | 0.9977 ／ 0.9868 ／ 0.9997 |
| Joint paired | 小红 ／ 小红 ／ 小红 | 小红 ／ 小红 ／ 小红 | 1.0000 ／ 0.9999 ／ 0.9945 |

每格按 17、41、73 号种子排列。

## 03　小明帮助了谁？

帮助小红的人是小明。帮助小明的人是小青。

标准答案为 **小红**。

| 模型 | 原始输出 |
|---|---|
| mix | 小明帮助小明。 |
| short | 小明。 |

| 提取器 | 首步或第一轮片段 | 最终答案 | 最大概率 |
|---|---|---|---|
| primary flat | 小红 ／ 红的人 ／ 小明 | 小红 ／ 红的人 ／ 是小青 | 0.3695 ／ 0.3060 ／ 0.2895 |
| primary augment | 是小青 ／ 小明 ／ 小明 | 是小青 ／ 小明 ／ 小明 | 0.7790 ／ 0.5821 ／ 0.4626 |
| primary same | 是小青 ／ 小明 ／ 小明 | 是小青 ／ 小青 ／ 小明 | 0.6095 ／ 0.4721 ／ 0.5054 |
| primary reverse | 小青 ／ 小明 ／ 小明 | 小青 ／ 小明 ／ 小明 | 0.9242 ／ 0.5211 ／ 0.4711 |
| primary paired | 小青 ／ 小明 ／ 小明 | 小青 ／ 小明 ／ 小明 | 0.6912 ／ 0.5624 ／ 0.5850 |
| Decode augment | 是小青 ／ 小红 ／ 小红 | 小明 ／ 小明 ／ 小明 | 0.8169 ／ 0.9950 ／ 0.8676 |
| Decode same | 是小青 ／ 小青 ／ 小红 | 小明 ／ 小明 ／ 小明 | 0.8986 ／ 0.8140 ／ 0.7256 |
| Decode reverse | 小青 ／ 小红 ／ 小红 | 小明 ／ 小明 ／ 小明 | 0.9964 ／ 0.9087 ／ 0.9928 |
| Decode paired | 小青 ／ 小青 ／ 小红 | 小明 ／ 小明 ／ 小明 | 0.9975 ／ 0.9721 ／ 0.9800 |
| Joint augment | 帮助小 ／ 是小青 ／ 是小青 | 帮助小 ／ 是小青 ／ 是小青 | 0.6458 ／ 0.4441 ／ 0.9160 |
| Joint same | 红的人 ／ 帮助小 ／ 小红 | 红的人 ／ 帮助小 ／ 小红 | 0.5658 ／ 0.8843 ／ 0.7369 |
| Joint reverse | 是小青 ／ 是小青 ／ 小青 | 是小青 ／ 是小青 ／ 小青 | 0.9962 ／ 0.5556 ／ 0.9975 |
| Joint paired | 是小青 ／ 帮助小 ／ 红的人 | 是小青 ／ 帮助小 ／ 红的人 | 0.9778 ／ 0.9941 ／ 0.5531 |

每格按 17、41、73 号种子排列。

## 04　小明帮助了一个人。这个人又拜访了谁？

小明帮助了小红。小红拜访了小林。小青拜访了小红。

标准答案为 **小林**。

| 模型 | 原始输出 |
|---|---|
| mix | 小明帮助小红。 |
| short | 小明。 |

| 提取器 | 首步或第一轮片段 | 最终答案 | 最大概率 |
|---|---|---|---|
| primary flat | 小红 ／ 小林 ／ 小林 | 小林 ／ 小林 ／ 小林 | 0.6700 ／ 0.7458 ／ 0.5617 |
| primary augment | 小明 ／ 小明 ／ 小明 | 小红 ／ 小红 ／ 小青 | 0.5652 ／ 0.4946 ／ 0.5086 |
| primary same | 小明 ／ 小明 ／ 小明 | 小红 ／ 小红 ／ 小红 | 0.4504 ／ 0.6074 ／ 0.4210 |
| primary reverse | 小明 ／ 小明 ／ 小明 | 小红 ／ 小红 ／ 小红 | 0.7844 ／ 0.6218 ／ 0.4025 |
| primary paired | 小明 ／ 小明 ／ 小明 | 小红 ／ 小红 ／ 小红 | 0.5710 ／ 0.5967 ／ 0.5675 |
| Decode augment | 小红 ／ 小红 ／ 小红 | 小青 ／ 小青 ／ 小青 | 0.7042 ／ 0.7597 ／ 0.8201 |
| Decode same | 小红 ／ 小红 ／ 小红 | 小青 ／ 小青 ／ 小青 | 0.5660 ／ 0.6305 ／ 0.6794 |
| Decode reverse | 小红 ／ 小红 ／ 小红 | 小青 ／ 小林 ／ 小青 | 0.8260 ／ 0.5115 ／ 0.8288 |
| Decode paired | 小红 ／ 小红 ／ 小红 | 小青 ／ 小青 ／ 小青 | 0.7000 ／ 0.6095 ／ 0.5722 |
| Joint augment | 小红 ／ 小红 ／ 小红 | 小林 ／ 小林 ／ 小青 | 0.5240 ／ 0.9994 ／ 0.5542 |
| Joint same | 小红 ／ 小红 ／ 小红 | 小林 ／ 小林 ／ 小青 | 0.9786 ／ 0.9971 ／ 0.5317 |
| Joint reverse | 小红 ／ 小红 ／ 小红 | 小林 ／ 小林 ／ 小林 | 0.9969 ／ 0.9987 ／ 0.9922 |
| Joint paired | 小红 ／ 小红 ／ 小红 | 小林 ／ 小林 ／ 小林 | 0.9995 ／ 0.9997 ／ 0.9995 |

每格按 17、41、73 号种子排列。

## 05　张明宇帮助了一个人。这个人又拜访了谁？

张明宇帮助了刘一帆。刘一帆拜访了陈晓雨。王小河拜访了刘一帆。

标准答案为 **陈晓雨**。

| 模型 | 原始输出 |
|---|---|
| mix | 刘一帆在中国大陆的历史上占据了一个重要的地位。 |
| short | 刘一帆在中国大陆的一个著名人物是刘一帆。 |

| 提取器 | 首步或第一轮片段 | 最终答案 | 最大概率 |
|---|---|---|---|
| primary flat | 刘一帆 ／ 陈晓雨 ／ 刘一帆 | 陈晓雨 ／ 陈晓雨 ／ 陈晓雨 | 0.5194 ／ 0.5143 ／ 0.7186 |
| primary augment | 张明宇 ／ 张明宇 ／ 刘一帆 | 刘一帆 ／ 王小河 ／ 刘一帆 | 0.3658 ／ 0.4079 ／ 0.4816 |
| primary same | 张明宇 ／ 刘一帆 ／ 刘一帆 | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 0.4331 ／ 0.4503 ／ 0.4750 |
| primary reverse | 张明宇 ／ 张明宇 ／ 刘一帆 | 刘一帆 ／ 王小河 ／ 刘一帆 | 0.4553 ／ 0.4213 ／ 0.4840 |
| primary paired | 张明宇 ／ 刘一帆 ／ 刘一帆 | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 0.4314 ／ 0.4590 ／ 0.5160 |
| Decode augment | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 陈晓雨 ／ 王小河 ／ 王小河 | 0.5246 ／ 0.5945 ／ 0.5485 |
| Decode same | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 陈晓雨 ／ 王小河 ／ 陈晓雨 | 0.6057 ／ 0.5909 ／ 0.5474 |
| Decode reverse | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 陈晓雨 ／ 王小河 ／ 陈晓雨 | 0.5337 ／ 0.6725 ／ 0.8105 |
| Decode paired | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 陈晓雨 ／ 王小河 ／ 陈晓雨 | 0.5914 ／ 0.5735 ／ 0.7141 |
| Joint augment | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 陈晓雨 ／ 陈晓雨 ／ 王小河 | 0.5472 ／ 0.9996 ／ 0.5495 |
| Joint same | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 陈晓雨 ／ 陈晓雨 ／ 王小河 | 0.9972 ／ 0.9994 ／ 0.5422 |
| Joint reverse | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 陈晓雨 ／ 陈晓雨 ／ 陈晓雨 | 0.9993 ／ 0.9995 ／ 0.9986 |
| Joint paired | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 陈晓雨 ／ 陈晓雨 ／ 陈晓雨 | 0.9997 ／ 0.9998 ／ 0.9995 |

每格按 17、41、73 号种子排列。

## 06　张明宇帮助的人拜访了谁？

张明宇帮助了刘一帆。刘一帆拜访了陈晓雨。王小河拜访了刘一帆。

标准答案为 **陈晓雨**。

| 模型 | 原始输出 |
|---|---|
| mix | 刘一帆拜访了陈晓雨。 |
| short | 刘一帆拜访了陈晓雨。 |

| 提取器 | 首步或第一轮片段 | 最终答案 | 最大概率 |
|---|---|---|---|
| primary flat | 王小河 ／ 王小河 ／ 王小河 | 刘一帆 ／ 王小河 ／ 刘一帆 | 0.5487 ／ 0.5619 ／ 0.6784 |
| primary augment | 张明宇 ／ 张明宇 ／ 刘一帆 | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 0.3810 ／ 0.3425 ／ 0.4692 |
| primary same | 张明宇 ／ 刘一帆 ／ 刘一帆 | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 0.4447 ／ 0.4381 ／ 0.4776 |
| primary reverse | 张明宇 ／ 张明宇 ／ 刘一帆 | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 0.4639 ／ 0.3607 ／ 0.5035 |
| primary paired | 张明宇 ／ 刘一帆 ／ 刘一帆 | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 0.4733 ／ 0.4535 ／ 0.5287 |
| Decode augment | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 王小河 ／ 陈晓雨 ／ 陈晓雨 | 0.4948 ／ 0.4566 ／ 0.5298 |
| Decode same | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 陈晓雨 ／ 王小河 ／ 陈晓雨 | 0.5399 ／ 0.4990 ／ 0.5169 |
| Decode reverse | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 陈晓雨 ／ 陈晓雨 ／ 陈晓雨 | 0.4909 ／ 0.4755 ／ 0.5027 |
| Decode paired | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 王小河 ／ 陈晓雨 ／ 陈晓雨 | 0.5574 ／ 0.4884 ／ 0.5576 |
| Joint augment | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 0.9985 ／ 0.9955 ／ 0.9999 |
| Joint same | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 0.9995 ／ 0.9982 ／ 0.9996 |
| Joint reverse | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 0.9997 ／ 0.9949 ／ 0.9999 |
| Joint paired | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 0.9955 ／ 0.9992 ／ 0.9995 |

每格按 17、41、73 号种子排列。

## 07　谁把书借给了刘一帆？

张明宇借给刘一帆一本书。王小河把书还给了陈晓雨。

标准答案为 **张明宇**。

| 模型 | 原始输出 |
|---|---|
| mix | 王小河。 |
| short | 刘一帆。 |

| 提取器 | 首步或第一轮片段 | 最终答案 | 最大概率 |
|---|---|---|---|
| primary flat | 张明宇 ／ 张明宇 ／ 晓雨 | 张明宇 ／ 张明宇 ／ 张明宇 | 0.6083 ／ 1.0000 ／ 0.9986 |
| primary augment | 张明宇 ／ 张明宇 ／ 张明宇 | 张明宇 ／ 张明宇 ／ 张明宇 | 0.7508 ／ 0.8122 ／ 0.5771 |
| primary same | 张明宇 ／ 张明宇 ／ 张明宇 | 张明宇 ／ 王小河 ／ 张明宇 | 0.7176 ／ 0.6066 ／ 0.6217 |
| primary reverse | 张明宇 ／ 张明宇 ／ 张明宇 | 张明宇 ／ 张明宇 ／ 张明宇 | 0.7116 ／ 0.4725 ／ 0.5998 |
| primary paired | 张明宇 ／ 张明宇 ／ 张明宇 | 张明宇 ／ 张明宇 ／ 张明宇 | 0.6361 ／ 0.4721 ／ 0.6365 |
| Decode augment | 张明宇 ／ 张明宇 ／ 张明宇 | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 0.9699 ／ 0.9736 ／ 0.9958 |
| Decode same | 张明宇 ／ 张明宇 ／ 张明宇 | 刘一帆 ／ 王小河 ／ 刘一帆 | 0.9944 ／ 0.4797 ／ 0.9949 |
| Decode reverse | 张明宇 ／ 张明宇 ／ 张明宇 | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 0.9980 ／ 0.5954 ／ 0.9983 |
| Decode paired | 张明宇 ／ 张明宇 ／ 张明宇 | 刘一帆 ／ 刘一帆 ／ 刘一帆 | 0.9888 ／ 0.6640 ／ 0.9986 |
| Joint augment | 张明宇 ／ 张明宇 ／ 张明宇 | 张明宇 ／ 张明宇 ／ 张明宇 | 1.0000 ／ 1.0000 ／ 1.0000 |
| Joint same | 张明宇 ／ 张明宇 ／ 张明宇 | 张明宇 ／ 张明宇 ／ 张明宇 | 0.9999 ／ 0.9999 ／ 1.0000 |
| Joint reverse | 张明宇 ／ 张明宇 ／ 张明宇 | 张明宇 ／ 张明宇 ／ 张明宇 | 0.9994 ／ 0.9998 ／ 0.9993 |
| Joint paired | 张明宇 ／ 张明宇 ／ 张明宇 | 张明宇 ／ 张明宇 ／ 张明宇 | 0.9999 ／ 1.0000 ／ 1.0000 |

每格按 17、41、73 号种子排列。

## 08　谁收到了蓝笔？

小林把蓝笔交给阿苏。阿苏把红笔交给小林。

标准答案为 **阿苏**。

| 模型 | 原始输出 |
|---|---|
| mix | 小林。 |
| short | 小林。 |

| 提取器 | 首步或第一轮片段 | 最终答案 | 最大概率 |
|---|---|---|---|
| primary flat | 阿苏把 ／ 交给阿 ／ 阿苏 | 阿苏 ／ 交给阿 ／ 阿苏 | 0.3707 ／ 0.6171 ／ 0.5641 |
| primary augment | 阿苏 ／ 小林 ／ 小林 | 小林 ／ 小林 ／ 小林 | 0.7041 ／ 0.5035 ／ 0.5486 |
| primary same | 小林 ／ 小林 ／ 小林 | 小林 ／ 小林 ／ 小林 | 0.6496 ／ 0.5046 ／ 0.5163 |
| primary reverse | 阿苏 ／ 小林 ／ 小林 | 小林 ／ 阿苏 ／ 小林 | 0.5679 ／ 0.5122 ／ 0.5184 |
| primary paired | 阿苏 ／ 小林 ／ 小林 | 小林 ／ 小林 ／ 小林 | 0.5759 ／ 0.4897 ／ 0.5397 |
| Decode augment | 阿苏 ／ 小林 ／ 小林 | 小林 ／ 阿苏 ／ 阿苏 | 0.8258 ／ 0.4959 ／ 0.5701 |
| Decode same | 小林 ／ 小林 ／ 小林 | 小林 ／ 阿苏 ／ 阿苏 | 0.5426 ／ 0.5609 ／ 0.5483 |
| Decode reverse | 阿苏 ／ 小林 ／ 小林 | 小林 ／ 阿苏 ／ 阿苏 | 0.6490 ／ 0.5454 ／ 0.5421 |
| Decode paired | 阿苏 ／ 小林 ／ 小林 | 小林 ／ 阿苏 ／ 阿苏 | 0.5879 ／ 0.4212 ／ 0.5287 |
| Joint augment | 阿苏 ／ 小林 ／ 小林 | 阿苏 ／ 小林 ／ 小林 | 0.6909 ／ 0.8467 ／ 0.5211 |
| Joint same | 小林 ／ 小林 ／ 阿苏 | 小林 ／ 小林 ／ 阿苏 | 0.9913 ／ 0.9924 ／ 0.9033 |
| Joint reverse | 阿苏 ／ 小林 ／ 小林 | 阿苏 ／ 小林 ／ 小林 | 0.5018 ／ 0.9408 ／ 0.9798 |
| Joint paired | 阿苏 ／ 阿苏 ／ 阿苏 | 阿苏 ／ 阿苏 ／ 阿苏 | 0.6762 ／ 0.7727 ／ 0.9723 |

每格按 17、41、73 号种子排列。

## 09　Who did Maya help?

Maya helped Omar. Tina helped Maya.

标准答案为 **Omar**。

| 模型 | 原始输出 |
|---|---|
| mix | Omar. |
| short | Omar. |

| 提取器 | 首步或第一轮片段 | 最终答案 | 最大概率 |
|---|---|---|---|
| primary flat | Omar ／ Tina helped Maya ／ Omar | Omar ／ Omar ／ Omar | 0.6874 ／ 0.9213 ／ 0.9998 |
| primary augment | Maya ／ Maya ／ Maya helped Omar | Maya ／ Maya ／ Maya | 0.9931 ／ 0.9976 ／ 0.9982 |
| primary same | Maya ／ Maya ／ Maya | Maya ／ Maya ／ Maya | 0.9963 ／ 0.9995 ／ 0.9958 |
| primary reverse | Maya ／ Maya ／ Maya | Maya ／ Maya ／ Maya | 0.9937 ／ 0.9988 ／ 0.9978 |
| primary paired | Maya ／ Maya ／ Maya | Maya ／ Maya ／ Maya | 0.9928 ／ 0.9986 ／ 0.9943 |
| Decode augment | Omar ／ Omar ／ Omar | Maya ／ Maya ／ Maya | 0.9993 ／ 0.9997 ／ 0.9998 |
| Decode same | Omar ／ Omar ／ Omar | Maya ／ Maya ／ Maya | 0.9994 ／ 0.9998 ／ 0.9999 |
| Decode reverse | Omar ／ Omar ／ Omar | Maya ／ Maya ／ Maya | 0.9993 ／ 0.9998 ／ 0.9999 |
| Decode paired | Omar ／ Omar ／ Omar | Maya ／ Maya ／ Maya | 0.9996 ／ 0.9999 ／ 0.9999 |
| Joint augment | Omar ／ Omar ／ Omar | Omar ／ Omar ／ Omar | 0.9997 ／ 0.9998 ／ 0.9999 |
| Joint same | Omar ／ Omar ／ Omar | Omar ／ Omar ／ Omar | 0.9999 ／ 1.0000 ／ 0.9999 |
| Joint reverse | Omar ／ Omar ／ Omar | Omar ／ Omar ／ Omar | 1.0000 ／ 0.9997 ／ 0.9999 |
| Joint paired | Omar ／ Omar ／ Omar | Omar ／ Omar ／ Omar | 1.0000 ／ 1.0000 ／ 0.9995 |

每格按 17、41、73 号种子排列。

## 10　Who did Maya help?

Omar was helped by Maya. Maya was helped by Tina.

标准答案为 **Omar**。

| 模型 | 原始输出 |
|---|---|
| mix | Omar. |
| short | Omar. |

| 提取器 | 首步或第一轮片段 | 最终答案 | 最大概率 |
|---|---|---|---|
| primary flat | Omar ／ Omar ／ Omar | Omar ／ Omar ／ Omar | 0.9538 ／ 0.5775 ／ 0.9998 |
| primary augment | Maya ／ Maya ／ Omar was helped | Maya ／ Maya ／ Maya | 0.7578 ／ 0.5864 ／ 0.5676 |
| primary same | Maya ／ Maya ／ Omar | Maya ／ Maya ／ Maya | 0.5666 ／ 0.6581 ／ 0.6096 |
| primary reverse | Maya ／ Maya ／ Maya | Maya ／ Maya ／ Maya | 0.7307 ／ 0.6461 ／ 0.5981 |
| primary paired | Maya ／ Maya ／ Maya | Maya ／ Maya ／ Maya | 0.7048 ／ 0.6484 ／ 0.6141 |
| Decode augment | Omar ／ Omar ／ Omar was helped | Maya ／ Maya ／ Maya | 0.9995 ／ 0.9998 ／ 0.9996 |
| Decode same | Omar ／ Omar ／ Omar | Maya ／ Maya ／ Maya | 0.9999 ／ 0.9999 ／ 0.9997 |
| Decode reverse | Omar ／ Omar ／ Omar | Maya ／ Maya ／ Maya | 0.9997 ／ 0.9998 ／ 0.9997 |
| Decode paired | Omar ／ Omar ／ Omar | Maya ／ Maya ／ Maya | 0.9999 ／ 0.9999 ／ 0.9998 |
| Joint augment | Omar ／ Omar ／ Omar | Omar ／ Omar ／ Omar | 0.9331 ／ 0.9940 ／ 0.9849 |
| Joint same | Omar ／ Omar ／ Omar | Omar ／ Omar ／ Omar | 0.9737 ／ 0.9965 ／ 0.9900 |
| Joint reverse | Omar ／ Omar ／ Omar | Omar ／ Omar ／ Omar | 0.9220 ／ 0.9942 ／ 0.9901 |
| Joint paired | Omar ／ Omar ／ Omar | Omar ／ Omar ／ Omar | 0.9471 ／ 0.9915 ／ 0.9861 |

每格按 17、41、73 号种子排列。

## 11　Who did Maya help?

The person who helped Omar was Maya. The person who helped Maya was Tina.

标准答案为 **Omar**。

| 模型 | 原始输出 |
|---|---|
| mix | Omar. |
| short | Omar. |

| 提取器 | 首步或第一轮片段 | 最终答案 | 最大概率 |
|---|---|---|---|
| primary flat | Omar was Maya ／ Omar was Maya ／ Tina | Tina ／ Tina ／ Tina | 0.5864 ／ 0.9368 ／ 0.8498 |
| primary augment | Maya ／ Maya ／ The person who | Maya ／ Maya ／ The person who | 0.9803 ／ 0.5487 ／ 0.9144 |
| primary same | Maya ／ The person who ／ The person | Maya ／ The person who ／ The person who | 0.9455 ／ 0.5827 ／ 0.7938 |
| primary reverse | Maya ／ The person who ／ The person who | Maya ／ The person who ／ The person who | 0.8697 ／ 0.5689 ／ 0.9545 |
| primary paired | The person who ／ The person who ／ The person who | The person who ／ The person who ／ Maya | 0.5953 ／ 0.5855 ／ 0.5261 |
| Decode augment | Maya ／ The person who ／ The person who | Maya ／ Maya ／ Maya | 0.6536 ／ 0.8951 ／ 0.7084 |
| Decode same | The person ／ The person who ／ The person | Maya ／ Maya ／ Maya | 0.9954 ／ 0.9683 ／ 0.7950 |
| Decode reverse | The person who ／ The person who ／ The person who | Maya ／ Maya ／ Maya | 0.9633 ／ 0.5785 ／ 0.8601 |
| Decode paired | The person who ／ The person who ／ The person who | Maya ／ Maya ／ Maya | 0.9951 ／ 0.8946 ／ 0.6857 |
| Joint augment | Omar ／ The person who ／ The person who | Omar ／ The person who ／ The person who | 0.9785 ／ 0.9282 ／ 0.9986 |
| Joint same | Omar ／ The person who ／ The person who | Omar ／ The person who ／ The person who | 0.8172 ／ 0.5736 ／ 0.9982 |
| Joint reverse | The person who ／ The person who ／ The person who | The person who ／ The person who ／ The person who | 0.7743 ／ 0.9994 ／ 0.9311 |
| Joint paired | Tina ／ The person who ／ The person who | Tina ／ The person who ／ The person who | 0.4710 ／ 0.6773 ／ 0.8011 |

每格按 17、41、73 号种子排列。

## 12　Maya helped someone. Who did that person visit?

Maya helped Omar. Omar visited Zoe. Tina visited Omar.

标准答案为 **Zoe**。

| 模型 | 原始输出 |
|---|---|
| mix | Omar. |
| short | Omar. |

| 提取器 | 首步或第一轮片段 | 最终答案 | 最大概率 |
|---|---|---|---|
| primary flat | Omar ／ Omar visited Zoe ／ Zoe | Zoe ／ Omar ／ Zoe | 0.5780 ／ 0.7808 ／ 0.7161 |
| primary augment | Maya ／ Maya ／ Maya helped Omar | Omar ／ Maya ／ Omar | 0.6699 ／ 0.9845 ／ 0.7485 |
| primary same | Maya ／ Maya ／ Maya | Omar ／ Maya ／ Omar | 0.7979 ／ 0.9583 ／ 0.8701 |
| primary reverse | Maya ／ Maya ／ Maya | Omar ／ Maya ／ Omar | 0.8300 ／ 0.8818 ／ 0.9746 |
| primary paired | Maya ／ Maya ／ Maya | Omar ／ Maya ／ Omar | 0.8943 ／ 0.8392 ／ 0.9785 |
| Decode augment | Omar ／ Omar ／ Omar | Tina ／ Tina ／ Tina | 0.9907 ／ 0.9964 ／ 0.9980 |
| Decode same | Omar ／ Omar ／ Omar | Tina ／ Tina ／ Tina | 0.9933 ／ 0.9987 ／ 0.9972 |
| Decode reverse | Omar ／ Omar ／ Omar | Tina ／ Tina ／ Tina | 0.8701 ／ 0.9421 ／ 0.9197 |
| Decode paired | Omar ／ Omar ／ Omar | Tina ／ Tina ／ Tina | 0.8760 ／ 0.9260 ／ 0.8017 |
| Joint augment | Omar ／ Omar ／ Omar | Zoe ／ Tina ／ Zoe | 0.5535 ／ 0.6097 ／ 0.5858 |
| Joint same | Omar ／ Omar ／ Omar | Zoe ／ Tina ／ Zoe | 0.5268 ／ 0.5103 ／ 0.5920 |
| Joint reverse | Omar ／ Omar ／ Omar | Zoe ／ Zoe ／ Zoe | 0.9116 ／ 0.9974 ／ 0.9975 |
| Joint paired | Omar ／ Omar ／ Omar | Tina ／ Tina ／ Zoe | 0.5067 ／ 0.6280 ／ 0.9996 |

每格按 17、41、73 号种子排列。

## 13　Who did the person Maya helped visit?

Maya helped Omar. Omar visited Zoe. Tina visited Omar.

标准答案为 **Zoe**。

| 模型 | 原始输出 |
|---|---|
| mix | Omar. |
| short | Omar. Tina. |

| 提取器 | 首步或第一轮片段 | 最终答案 | 最大概率 |
|---|---|---|---|
| primary flat | Omar ／ Omar visited Zoe ／ Omar | Omar ／ Omar ／ Zoe | 0.5386 ／ 0.7789 ／ 0.8373 |
| primary augment | Maya ／ Maya ／ Maya helped Omar | Maya ／ Maya ／ Maya | 0.9914 ／ 0.9993 ／ 0.9751 |
| primary same | Maya ／ Maya ／ Maya | Maya ／ Maya ／ Maya | 0.9923 ／ 0.9997 ／ 0.6178 |
| primary reverse | Maya ／ Maya ／ Maya | Maya ／ Maya ／ Maya | 0.9860 ／ 0.9989 ／ 0.9936 |
| primary paired | Maya ／ Maya ／ Maya | Maya ／ Maya ／ Maya | 0.9870 ／ 0.9995 ／ 0.9765 |
| Decode augment | Omar ／ Omar ／ Omar | Maya ／ Maya ／ Maya | 0.5502 ／ 0.7381 ／ 0.5921 |
| Decode same | Omar ／ Omar ／ Omar | Maya ／ Tina ／ Maya | 0.6411 ／ 0.6850 ／ 0.5198 |
| Decode reverse | Omar ／ Omar ／ Omar | Tina ／ Tina ／ Maya | 0.5185 ／ 0.5571 ／ 0.8534 |
| Decode paired | Omar ／ Omar ／ Omar | Maya ／ Maya ／ Maya | 0.5372 ／ 0.5361 ／ 0.6416 |
| Joint augment | Omar ／ Omar ／ Omar | Omar ／ Omar ／ Omar | 0.9998 ／ 0.8397 ／ 0.9979 |
| Joint same | Omar ／ Omar ／ Omar | Omar ／ Omar ／ Omar | 1.0000 ／ 0.8568 ／ 0.9988 |
| Joint reverse | Omar ／ Omar ／ Omar | Omar ／ Omar ／ Omar | 0.9999 ／ 0.8783 ／ 0.9999 |
| Joint paired | Omar ／ Omar ／ Omar | Omar ／ Tina ／ Omar | 1.0000 ／ 0.5956 ／ 0.9992 |

每格按 17、41、73 号种子排列。

## 14　Maya invited someone. Who praised that person?

Maya invited Omar. Tina invited Maya. Omar praised Ben. Ava praised Omar.

标准答案为 **Ava**。

| 模型 | 原始输出 |
|---|---|
| mix | Your name is Omar. |
| short | Yes, Omar. Ava. Tina. Tina. Tina. Tina. Tina. |

| 提取器 | 首步或第一轮片段 | 最终答案 | 最大概率 |
|---|---|---|---|
| primary flat | Omar ／ Omar ／ Omar | Ava ／ Ava ／ Ava | 0.6343 ／ 0.5811 ／ 0.5533 |
| primary augment | Maya ／ Maya ／ Maya invited Omar | Omar ／ Maya ／ Omar | 0.6881 ／ 0.8958 ／ 0.7305 |
| primary same | Maya ／ Maya ／ Maya | Omar ／ Maya ／ Omar | 0.7737 ／ 0.5965 ／ 0.6290 |
| primary reverse | Maya ／ Maya ／ Maya | Omar ／ Maya ／ Omar | 0.9087 ／ 0.7449 ／ 0.7933 |
| primary paired | Maya ／ Maya ／ Maya | Omar ／ Maya ／ Omar | 0.8967 ／ 0.7550 ／ 0.8663 |
| Decode augment | Omar ／ Omar ／ Omar | Ava ／ Ava ／ Ava | 0.8708 ／ 0.9765 ／ 0.9934 |
| Decode same | Omar ／ Omar ／ Omar | Ava ／ Ava ／ Ava | 0.9768 ／ 0.9972 ／ 0.9957 |
| Decode reverse | Omar ／ Omar ／ Omar | Ava ／ Ava ／ Ava | 0.8320 ／ 0.8564 ／ 0.8744 |
| Decode paired | Omar ／ Omar ／ Omar | Ava ／ Ava ／ Ava | 0.8178 ／ 0.8190 ／ 0.5657 |
| Joint augment | Omar ／ Omar ／ Omar | Ava ／ Ava ／ Ben | 0.5047 ／ 0.7117 ／ 0.6112 |
| Joint same | Omar ／ Omar ／ Omar | Ben ／ Ava ／ Ava | 0.5153 ／ 0.6678 ／ 0.5664 |
| Joint reverse | Omar ／ Omar ／ Omar | Ben ／ Ava ／ Ava | 0.9209 ／ 0.9983 ／ 0.9996 |
| Joint paired | Omar ／ Omar ／ Omar | Ava ／ Ava ／ Ava | 0.6102 ／ 0.7031 ／ 0.9991 |

每格按 17、41、73 号种子排列。

## 15　Who lent Omar the blue pen?

Maya lent Omar a blue pen. Rita lent Omar a red pen.

标准答案为 **Maya**。

| 模型 | 原始输出 |
|---|---|
| mix | Rita lent Omar a blue pen. |
| short | Rita lent Omar a blue pen. |

| 提取器 | 首步或第一轮片段 | 最终答案 | 最大概率 |
|---|---|---|---|
| primary flat | Maya lent Omar ／ Maya lent Omar ／ Rita lent | Omar a ／ Omar a ／ Rita lent | 0.9658 ／ 0.9218 ／ 0.6003 |
| primary augment | Omar a ／ Maya lent ／ Maya lent Omar | Rita lent ／ Maya lent ／ lent Omar | 0.4020 ／ 0.2669 ／ 0.3262 |
| primary same | Rita lent ／ Maya lent ／ Omar a | Rita lent ／ Maya lent ／ Omar a | 0.5763 ／ 0.4972 ／ 0.7335 |
| primary reverse | Omar a ／ lent Omar ／ lent Omar | Rita lent ／ Rita lent ／ Omar a | 0.7809 ／ 0.3372 ／ 0.5150 |
| primary paired | Maya lent ／ Maya lent ／ lent Omar | Rita lent ／ lent Omar ／ lent Omar | 0.4555 ／ 0.3967 ／ 0.3542 |
| Decode augment | Maya lent ／ Maya ／ a blue pen | Rita lent ／ Omar a ／ lent Omar | 0.5217 ／ 0.5936 ／ 0.4685 |
| Decode same | Rita lent ／ Maya lent ／ Maya | Omar a ／ Omar a ／ Omar a | 0.9006 ／ 0.7166 ／ 0.8661 |
| Decode reverse | Rita lent ／ Maya lent ／ a red pen | Omar a ／ Omar a ／ Omar a | 0.9934 ／ 0.5971 ／ 0.7055 |
| Decode paired | Rita lent ／ Maya ／ pen | Omar a ／ Omar a ／ Omar a | 0.9368 ／ 0.8428 ／ 0.6122 |
| Joint augment | Rita lent ／ Rita lent ／ Rita lent | Rita lent ／ Rita lent ／ Rita lent | 0.4613 ／ 0.6220 ／ 0.8254 |
| Joint same | Rita lent ／ Maya lent ／ Rita lent | Rita lent ／ Maya lent ／ Rita lent | 0.6812 ／ 0.8103 ／ 0.9675 |
| Joint reverse | Rita lent ／ Maya lent ／ Rita lent | Rita lent ／ Maya lent ／ Rita lent | 0.9253 ／ 0.9523 ／ 0.8932 |
| Joint paired | a blue pen ／ Rita lent ／ Rita | a blue pen ／ Rita lent ／ Rita | 0.7700 ／ 0.8377 ／ 0.5477 |

每格按 17、41、73 号种子排列。

## 16　Who got the ticket from Alex?

Alex handed Rosa the ticket. Later Rosa called Yan.

标准答案为 **Rosa**。

| 模型 | 原始输出 |
|---|---|
| mix | Let's start with a new ticket. We can start with a new ticket. We can start with a |
| short | Losa. |

| 提取器 | 首步或第一轮片段 | 最终答案 | 最大概率 |
|---|---|---|---|
| primary flat | Rosa ／ Alex handed Rosa ／ Rosa | Rosa ／ Yan ／ Rosa | 0.8851 ／ 0.8903 ／ 0.9646 |
| primary augment | Rosa the ／ Rosa the ／ Alex handed Rosa | Rosa the ／ Rosa the ／ the ticket | 0.5396 ／ 0.3930 ／ 0.4636 |
| primary same | Rosa ／ the ticket ／ Rosa | Rosa ／ the ticket ／ Rosa | 0.8143 ／ 0.6507 ／ 0.7322 |
| primary reverse | the ticket ／ the ticket ／ the ticket | the ticket ／ the ticket ／ the ticket | 0.4479 ／ 0.4961 ／ 0.4636 |
| primary paired | Rosa ／ the ticket ／ the ticket | Rosa ／ the ticket ／ the ticket | 0.4804 ／ 0.3742 ／ 0.4454 |
| Decode augment | Rosa the ／ Rosa ／ Alex handed Rosa | the ticket ／ the ticket ／ the ticket | 0.4967 ／ 0.6152 ／ 0.8858 |
| Decode same | Rosa ／ Rosa ／ Rosa | Alex ／ the ticket ／ Alex | 0.8842 ／ 0.8518 ／ 0.7836 |
| Decode reverse | Rosa ／ Rosa ／ Rosa | the ticket ／ the ticket ／ the ticket | 0.7549 ／ 0.9542 ／ 0.8247 |
| Decode paired | Rosa ／ Rosa ／ Rosa | the ticket ／ the ticket ／ the ticket | 0.7680 ／ 0.9557 ／ 0.6344 |
| Joint augment | Alex handed Rosa ／ Alex handed Rosa ／ Alex handed Rosa | Alex handed Rosa ／ Alex handed Rosa ／ Alex handed Rosa | 0.6890 ／ 0.4236 ／ 0.8680 |
| Joint same | Alex handed Rosa ／ Alex handed Rosa ／ Rosa | Alex handed Rosa ／ Alex handed Rosa ／ Rosa | 0.7323 ／ 0.5008 ／ 0.5691 |
| Joint reverse | Alex handed Rosa ／ Rosa the ticket ／ Rosa | Alex handed Rosa ／ Rosa the ticket ／ Rosa | 0.5807 ／ 0.9315 ／ 0.4910 |
| Joint paired | Alex handed Rosa ／ Rosa ／ Alex handed Rosa | Alex handed Rosa ／ Rosa ／ Alex handed Rosa | 0.8732 ／ 0.5697 ／ 0.8360 |

每格按 17、41、73 号种子排列。

## 17　苏琪拜访了一个人。这个人又帮助了谁？

苏琪拜访了林芝。林芝帮助了顾时。何晴帮助了林芝。

标准答案为 **顾时**。

| 模型 | 原始输出 |
|---|---|
| mix | 林芝帮他帮他帮他帮他，帮他解开了一个关于林芝的故 |
| short | 苏琪拜访了林芝。 |

| 提取器 | 首步或第一轮片段 | 最终答案 | 最大概率 |
|---|---|---|---|
| primary flat | 顾时 ／ 林芝 ／ 顾时 | 林芝 ／ 林芝 ／ 林芝 | 0.5504 ／ 0.5459 ／ 0.5752 |
| primary augment | 林芝 ／ 苏琪 ／ 林芝 | 林芝 ／ 林芝 ／ 林芝 | 0.5764 ／ 0.5530 ／ 0.5559 |
| primary same | 林芝 ／ 苏琪 ／ 林芝 | 林芝 ／ 林芝 ／ 林芝 | 0.5774 ／ 0.4946 ／ 0.6170 |
| primary reverse | 林芝 ／ 林芝 ／ 林芝 | 林芝 ／ 林芝 ／ 林芝 | 0.6763 ／ 0.5570 ／ 0.5501 |
| primary paired | 苏琪 ／ 苏琪 ／ 林芝 | 林芝 ／ 林芝 ／ 林芝 | 0.7033 ／ 0.4847 ／ 0.5116 |
| Decode augment | 林芝 ／ 林芝 ／ 林芝 | 何晴 ／ 何晴 ／ 何晴 | 0.9183 ／ 0.8325 ／ 0.7152 |
| Decode same | 林芝 ／ 林芝 ／ 林芝 | 何晴 ／ 何晴 ／ 何晴 | 0.8388 ／ 0.8197 ／ 0.7503 |
| Decode reverse | 林芝 ／ 林芝 ／ 林芝 | 何晴 ／ 何晴 ／ 何晴 | 0.7871 ／ 0.7178 ／ 0.6643 |
| Decode paired | 林芝 ／ 林芝 ／ 林芝 | 何晴 ／ 何晴 ／ 何晴 | 0.8008 ／ 0.7375 ／ 0.6306 |
| Joint augment | 林芝 ／ 林芝 ／ 林芝 | 何晴 ／ 顾时 ／ 何晴 | 0.6112 ／ 0.9996 ／ 0.5797 |
| Joint same | 林芝 ／ 林芝 ／ 林芝 | 顾时 ／ 顾时 ／ 何晴 | 0.9961 ／ 0.9996 ／ 0.6293 |
| Joint reverse | 林芝 ／ 林芝 ／ 林芝 | 顾时 ／ 顾时 ／ 顾时 | 0.9995 ／ 0.9998 ／ 0.9993 |
| Joint paired | 林芝 ／ 林芝 ／ 林芝 | 顾时 ／ 顾时 ／ 顾时 | 0.9994 ／ 0.9999 ／ 0.9999 |

每格按 17、41、73 号种子排列。

## 18　苏琪拜访了一个人。这个人又帮助了谁？

林芝被苏琪拜访了。顾时被林芝帮助了。林芝被何晴帮助了。

标准答案为 **顾时**。

| 模型 | 原始输出 |
|---|---|
| mix | 林芝被苏琪拜访了一个被苏琪拜访的人，他们的帮 |
| short | 林芝被苏琪拜访了一个人，他们的帮助是一个好人。 |

| 提取器 | 首步或第一轮片段 | 最终答案 | 最大概率 |
|---|---|---|---|
| primary flat | 林芝 ／ 林芝 ／ 顾时 | 顾时 ／ 林芝 ／ 林芝 | 0.5880 ／ 0.5277 ／ 0.5490 |
| primary augment | 林芝 ／ 林芝 ／ 林芝 | 林芝 ／ 林芝 ／ 林芝 | 0.4556 ／ 0.4604 ／ 0.5207 |
| primary same | 林芝 ／ 林芝 ／ 林芝 | 何晴 ／ 林芝 ／ 林芝 | 0.4904 ／ 0.4087 ／ 0.4577 |
| primary reverse | 林芝 ／ 林芝 ／ 林芝 | 林芝 ／ 林芝 ／ 林芝 | 0.5128 ／ 0.4683 ／ 0.5068 |
| primary paired | 林芝 ／ 林芝 ／ 林芝 | 林芝 ／ 林芝 ／ 林芝 | 0.5187 ／ 0.4516 ／ 0.5001 |
| Decode augment | 林芝 ／ 林芝 ／ 林芝 | 何晴 ／ 何晴 ／ 何晴 | 0.7497 ／ 0.5477 ／ 0.6457 |
| Decode same | 林芝 ／ 林芝 ／ 林芝 | 何晴 ／ 顾时 ／ 何晴 | 0.7801 ／ 0.5189 ／ 0.5151 |
| Decode reverse | 林芝 ／ 林芝 ／ 林芝 | 何晴 ／ 何晴 ／ 何晴 | 0.7351 ／ 0.5491 ／ 0.6160 |
| Decode paired | 林芝 ／ 林芝 ／ 林芝 | 何晴 ／ 何晴 ／ 何晴 | 0.7836 ／ 0.5555 ／ 0.6019 |
| Joint augment | 林芝 ／ 林芝 ／ 林芝 | 何晴 ／ 顾时 ／ 何晴 | 0.6292 ／ 0.9996 ／ 0.6246 |
| Joint same | 林芝 ／ 林芝 ／ 林芝 | 顾时 ／ 顾时 ／ 何晴 | 0.9946 ／ 0.9996 ／ 0.6443 |
| Joint reverse | 林芝 ／ 林芝 ／ 林芝 | 顾时 ／ 顾时 ／ 顾时 | 0.9993 ／ 0.9988 ／ 0.9995 |
| Joint paired | 林芝 ／ 林芝 ／ 林芝 | 顾时 ／ 顾时 ／ 顾时 | 0.9994 ／ 0.9999 ／ 0.9998 |

每格按 17、41、73 号种子排列。

## 19　Jamie visited someone. Who did that person help?

Jamie visited Aria. Aria helped Logan. Eden helped Aria.

标准答案为 **Logan**。

| 模型 | 原始输出 |
|---|---|
| mix | Ella. Eden. Eden. |
| short | Earth. |

| 提取器 | 首步或第一轮片段 | 最终答案 | 最大概率 |
|---|---|---|---|
| primary flat | Aria ／ Aria ／ Aria | Aria ／ Aria ／ Logan | 0.6820 ／ 0.7125 ／ 0.4760 |
| primary augment | Jamie ／ Jamie ／ Jamie visited Aria | Aria ／ Aria ／ Aria | 0.6091 ／ 0.3387 ／ 0.6344 |
| primary same | Jamie ／ Jamie ／ Jamie | Logan ／ Eden ／ Aria | 0.4599 ／ 0.2625 ／ 0.7276 |
| primary reverse | Jamie ／ Jamie ／ Jamie | Aria ／ Jamie ／ Aria | 0.6432 ／ 0.4086 ／ 0.7878 |
| primary paired | Jamie ／ Jamie ／ Jamie | Aria ／ Aria ／ Aria | 0.4811 ／ 0.3307 ／ 0.5615 |
| Decode augment | Aria ／ Aria ／ Aria | Logan ／ Logan ／ Logan | 0.9092 ／ 0.6155 ／ 0.5781 |
| Decode same | Aria ／ Aria ／ Aria | Logan ／ Eden ／ Eden | 0.8090 ／ 0.6424 ／ 0.5112 |
| Decode reverse | Aria ／ Aria ／ Aria | Logan ／ Eden ／ Logan | 0.5725 ／ 0.5817 ／ 0.7761 |
| Decode paired | Aria ／ Aria ／ Aria | Logan ／ Logan ／ Logan | 0.7150 ／ 0.5593 ／ 0.5392 |
| Joint augment | Aria ／ Aria ／ Aria | Logan ／ Logan ／ Logan | 0.6315 ／ 0.6051 ／ 0.7532 |
| Joint same | Aria ／ Aria ／ Aria | Logan ／ Logan ／ Logan | 0.6324 ／ 0.7249 ／ 0.6862 |
| Joint reverse | Aria ／ Aria ／ Aria | Logan ／ Logan ／ Logan | 0.9299 ／ 0.9899 ／ 0.9955 |
| Joint paired | Aria ／ Aria ／ Aria | Logan ／ Logan ／ Logan | 0.6662 ／ 0.6001 ／ 0.9983 |

每格按 17、41、73 号种子排列。

## 20　Jamie visited someone. Who did that person help?

Aria was visited by Jamie. Logan was helped by Aria. Aria was helped by Eden.

标准答案为 **Logan**。

| 模型 | 原始输出 |
|---|---|
| mix | Below is a very important person. He helped by the people. He helped by the people. |
| short | Aria. |

| 提取器 | 首步或第一轮片段 | 最终答案 | 最大概率 |
|---|---|---|---|
| primary flat | Aria ／ Logan ／ Aria | Logan ／ Aria ／ Logan | 0.5776 ／ 0.5398 ／ 0.5093 |
| primary augment | Jamie ／ Jamie ／ Aria was visited | Aria ／ Aria ／ Aria | 0.6345 ／ 0.6779 ／ 0.5489 |
| primary same | Jamie ／ Jamie ／ Aria | Aria ／ Aria ／ Aria | 0.6133 ／ 0.4361 ／ 0.5551 |
| primary reverse | Jamie ／ Jamie ／ Aria | Aria ／ Aria ／ Aria | 0.5049 ／ 0.4347 ／ 0.5664 |
| primary paired | Jamie ／ Jamie ／ Aria | Eden ／ Eden ／ Aria | 0.4282 ／ 0.4765 ／ 0.5866 |
| Decode augment | Aria ／ Aria ／ Aria was visited | Logan ／ Logan ／ Logan | 0.8742 ／ 0.6988 ／ 0.5135 |
| Decode same | Aria ／ Aria ／ Aria | Logan ／ Logan ／ Logan | 0.7301 ／ 0.5243 ／ 0.5280 |
| Decode reverse | Aria ／ Aria ／ Aria | Logan ／ Logan ／ Eden | 0.5444 ／ 0.5074 ／ 0.6848 |
| Decode paired | Aria ／ Aria ／ Aria | Eden ／ Logan ／ Eden | 0.6204 ／ 0.5069 ／ 0.6383 |
| Joint augment | Aria ／ Aria ／ Aria | Eden ／ Eden ／ Eden | 0.5489 ／ 0.5844 ／ 0.5221 |
| Joint same | Aria ／ Aria ／ Aria | Logan ／ Eden ／ Eden | 0.5090 ／ 0.5934 ／ 0.6070 |
| Joint reverse | Aria ／ Aria ／ Aria | Eden ／ Logan ／ Logan | 0.9029 ／ 0.9932 ／ 0.9905 |
| Joint paired | Aria ／ Aria ／ Aria | Eden ／ Eden ／ Logan | 0.5791 ／ 0.7058 ／ 0.9973 |

每格按 17、41、73 号种子排列。
