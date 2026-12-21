# 16 道中英文短题

这些手写题用于检查具体问题，不属于未见盲测。每个模型保留所有输出。带两步的问题在识别到既定问句时使用手工拆问规则。评分为去除两端空白后完整字符串等于正确名字。

| 模型 | 中文 /8 | 英文 /8 | 合计 /16 |
| --- | --- | --- | --- |
| main-soft-17 | 2 | 3 | 5 |
| main-soft-41 | 2 | 5 | 7 |
| main-soft-73 | 1 | 6 | 7 |
| main-join-17 | 2 | 5 | 7 |
| main-join-41 | 2 | 5 | 7 |
| main-join-73 | 4 | 6 | 10 |
| main-marginal-17 | 2 | 6 | 8 |
| main-marginal-41 | 2 | 4 | 6 |
| main-marginal-73 | 1 | 7 | 8 |
| root-soft-17 | 2 | 6 | 8 |
| root-soft-41 | 2 | 6 | 8 |
| root-soft-73 | 2 | 6 | 8 |
| root-join-17 | 4 | 6 | 10 |
| root-join-41 | 2 | 6 | 8 |
| root-join-73 | 2 | 7 | 9 |
| root-marginal-17 | 3 | 6 | 9 |
| root-marginal-41 | 2 | 6 | 8 |
| root-marginal-73 | 3 | 6 | 9 |
| branch-soft-17 | 2 | 5 | 7 |
| branch-soft-41 | 2 | 4 | 6 |
| branch-soft-73 | 2 | 7 | 9 |
| branch-join-17 | 2 | 5 | 7 |
| branch-join-41 | 2 | 6 | 8 |
| branch-join-73 | 2 | 6 | 8 |
| branch-marginal-17 | 2 | 6 | 8 |
| branch-marginal-41 | 2 | 6 | 8 |
| branch-marginal-73 | 2 | 7 | 9 |
| varied-soft-17 | 6 | 6 | 12 |
| varied-soft-41 | 5 | 5 | 10 |
| varied-soft-73 | 6 | 6 | 12 |
| varied-join-17 | 6 | 6 | 12 |
| varied-join-41 | 6 | 5 | 11 |
| varied-join-73 | 7 | 5 | 12 |
| varied-marginal-17 | 6 | 7 | 13 |
| varied-marginal-41 | 5 | 6 | 11 |
| varied-marginal-73 | 6 | 6 | 12 |

## 1　小明帮助了谁？

小明帮助了小红。小青帮助了小明。

目标人名为 **小红**。三格依次是 17、41、73 号种子。

| 模型 | 17 | 41 | 73 |
| --- | --- | --- | --- |
| main-soft | 小青帮 | 了小红 | 了小明 |
| main-join | 红 | 小青帮 | 小红 ✓ |
| main-marginal | 小青帮 | 了小红 | 小青帮 |
| root-soft | 小青帮 | 小青帮 | 小青帮 |
| root-join | 小红 ✓ | 小青帮 | 小青帮 |
| root-marginal | 红 | 小青帮 | 小青帮 |
| branch-soft | 红 | 了小红 | 了小红 |
| branch-join | 了小红 | 了小红 | 了小红 |
| branch-marginal | 红 | 了小红 | 红 |
| varied-soft | 小红 ✓ | 小红 ✓ | 小红 ✓ |
| varied-join | 小红 ✓ | 小红 ✓ | 小红 ✓ |
| varied-marginal | 小红 ✓ | 小红 ✓ | 小红 ✓ |

## 2　小明帮助了谁？

小红被小明帮助了。小明被小青帮助了。

目标人名为 **小红**。三格依次是 17、41、73 号种子。

| 模型 | 17 | 41 | 73 |
| --- | --- | --- | --- |
| main-soft | 小红被 | 明被小 | 小明被 |
| main-join | 小红被 | 明被小 | 明被小 |
| main-marginal | 小红被 | 小明被 | 小明被 |
| root-soft | 小红被 | 红被小 | 小红被 |
| root-join | 小红被 | 小明被 | 小红被 |
| root-marginal | 小明被 | 小明被 | 小红被 |
| branch-soft | 小红被 | 小红被 | 小红被 |
| branch-join | 小红被 | 小明被 | 小红被 |
| branch-marginal | 小红被 | 红 | 小红被 |
| varied-soft | 小红 ✓ | 小红 ✓ | 小红 ✓ |
| varied-join | 小红 ✓ | 小红 ✓ | 小红 ✓ |
| varied-marginal | 小红 ✓ | 小红 ✓ | 小红 ✓ |

## 3　小明帮助了谁？

帮助小红的人是小明。帮助小明的人是小青。

目标人名为 **小红**。三格依次是 17、41、73 号种子。

| 模型 | 17 | 41 | 73 |
| --- | --- | --- | --- |
| main-soft | 红的人 | 是小青 | 是小青 |
| main-join | 红的人 | 红的人 | 是小青 |
| main-marginal | 小红的 | 帮助小 | 是小明 |
| root-soft | 红的人 | 帮助小 | 小红的 |
| root-join | 红的人 | 红的人 | 是小青 |
| root-marginal | 是小青 | 是小青 | 红的人 |
| branch-soft | 红的人 | 是小青 | 是小青 |
| branch-join | 人 | 是小青 | 是小青 |
| branch-marginal | 小 | 红的人 | 是小青 |
| varied-soft | 的人 | 帮助小 | 红的人 |
| varied-join | 的人 | 的人 | 是小青 |
| varied-marginal | 的人 | 的人是 | 是小青 |

## 4　小明帮助了一个人。这个人又拜访了谁？

小明帮助了小红。小红拜访了小林。小青拜访了小红。

目标人名为 **小林**。三格依次是 17、41、73 号种子。

| 模型 | 17 | 41 | 73 |
| --- | --- | --- | --- |
| main-soft | 小 → 了小红 | 了小红 → 了小林 | 了小红 → 了小林 |
| main-join | 林 → 小青拜 | 了小红 → 了小林 | 小红 → 小林 ✓ |
| main-marginal | 小 → 小青拜 | 了小红 → 了小林 | 小 → 小青拜 |
| root-soft | 了小红 → 了小林 | 了小红 → 了小林 | 小红 → 小青拜 |
| root-join | 小红 → 小林 ✓ | 了小红 → 林 | 了小红 → 林 |
| root-marginal | 红 → 小青拜 | 了小红 → 了小林 | 小红 → 小青 |
| branch-soft | 红 → 小 | 了小红 → 了小林 | 了小红 → 了小林 |
| branch-join | 红 → 小 | 了小红 → 了小林 | 了小红 → 林 |
| branch-marginal | 红 → 小青拜 | 了小红 → 林 | 红 → 了小林 |
| varied-soft | 小红 → 小林 ✓ | 小红 → 小林 ✓ | 小红 → 小林 ✓ |
| varied-join | 小红 → 小林 ✓ | 小红 → 小林 ✓ | 小红 → 小林 ✓ |
| varied-marginal | 小红 → 小林 ✓ | 小红 → 小林 ✓ | 小红 → 小林 ✓ |

## 5　张明宇帮助了一个人。这个人又拜访了谁？

张明宇帮助了刘一帆。刘一帆拜访了陈晓雨。王小河拜访了刘一帆。

目标人名为 **陈晓雨**。三格依次是 17、41、73 号种子。

| 模型 | 17 | 41 | 73 |
| --- | --- | --- | --- |
| main-soft | 刘一帆 → 陈晓雨 ✓ | 刘一帆 → 陈晓雨 ✓ | 刘一帆 → 陈晓雨 ✓ |
| main-join | 刘一帆 → 陈晓雨 ✓ | 刘一帆 → 陈晓雨 ✓ | 刘一帆 → 陈晓雨 ✓ |
| main-marginal | 刘一帆 → 陈晓雨 ✓ | 刘一帆 → 陈晓雨 ✓ | 刘一帆 → 陈晓雨 ✓ |
| root-soft | 刘一帆 → 陈晓雨 ✓ | 刘一帆 → 陈晓雨 ✓ | 刘一帆 → 陈晓雨 ✓ |
| root-join | 刘一帆 → 陈晓雨 ✓ | 刘一帆 → 陈晓雨 ✓ | 刘一帆 → 陈晓雨 ✓ |
| root-marginal | 刘一帆 → 陈晓雨 ✓ | 刘一帆 → 陈晓雨 ✓ | 刘一帆 → 陈晓雨 ✓ |
| branch-soft | 刘一帆 → 陈晓雨 ✓ | 刘一帆 → 陈晓雨 ✓ | 刘一帆 → 陈晓雨 ✓ |
| branch-join | 刘一帆 → 陈晓雨 ✓ | 刘一帆 → 陈晓雨 ✓ | 刘一帆 → 陈晓雨 ✓ |
| branch-marginal | 刘一帆 → 陈晓雨 ✓ | 刘一帆 → 陈晓雨 ✓ | 刘一帆 → 陈晓雨 ✓ |
| varied-soft | 刘一帆 → 陈晓雨 ✓ | 刘一帆 → 陈晓雨 ✓ | 刘一帆 → 陈晓雨 ✓ |
| varied-join | 刘一帆 → 陈晓雨 ✓ | 刘一帆 → 陈晓雨 ✓ | 刘一帆 → 陈晓雨 ✓ |
| varied-marginal | 刘一帆 → 陈晓雨 ✓ | 刘一帆 → 陈晓雨 ✓ | 刘一帆 → 陈晓雨 ✓ |

## 6　张明宇帮助的人拜访了谁？

张明宇帮助了刘一帆。刘一帆拜访了陈晓雨。王小河拜访了刘一帆。

目标人名为 **陈晓雨**。三格依次是 17、41、73 号种子。

| 模型 | 17 | 41 | 73 |
| --- | --- | --- | --- |
| main-soft | 刘一帆 | 刘一帆 | 王小河 |
| main-join | 王小河 | 王小河 | 王小河 |
| main-marginal | 王小河 | 刘一帆 | 王小河 |
| root-soft | 王小河 | 刘一帆 | 刘一帆 |
| root-join | 刘一帆 | 刘一帆 | 刘一帆 |
| root-marginal | 陈晓雨 ✓ | 刘一帆 | 陈晓雨 ✓ |
| branch-soft | 刘一帆 | 刘一帆 | 刘一帆 |
| branch-join | 刘一帆 | 刘一帆 | 刘一帆 |
| branch-marginal | 刘一帆 | 刘一帆 | 刘一帆 |
| varied-soft | 刘一帆 | 刘一帆 | 刘一帆 |
| varied-join | 刘一 | 刘一帆 | 陈晓雨 ✓ |
| varied-marginal | 刘一帆 | 刘一帆 | 刘一帆 |

## 7　谁把书借给了刘一帆？

张明宇借给刘一帆一本书。王小河把书还给了陈晓雨。

目标人名为 **张明宇**。三格依次是 17、41、73 号种子。

| 模型 | 17 | 41 | 73 |
| --- | --- | --- | --- |
| main-soft | 张明宇 ✓ | 张明宇 ✓ | 陈晓雨 |
| main-join | 张明宇 ✓ | 张明宇 ✓ | 张明宇 ✓ |
| main-marginal | 张明宇 ✓ | 张明宇 ✓ | 陈晓雨 |
| root-soft | 张明宇 ✓ | 张明宇 ✓ | 张明宇 ✓ |
| root-join | 张明宇 ✓ | 张明宇 ✓ | 张明宇 ✓ |
| root-marginal | 张明宇 ✓ | 张明宇 ✓ | 张明宇 ✓ |
| branch-soft | 张明宇 ✓ | 张明宇 ✓ | 张明宇 ✓ |
| branch-join | 张明宇 ✓ | 张明宇 ✓ | 张明宇 ✓ |
| branch-marginal | 张明宇 ✓ | 张明宇 ✓ | 张明宇 ✓ |
| varied-soft | 张明宇 ✓ | 张明宇 ✓ | 张明宇 ✓ |
| varied-join | 张明宇 ✓ | 张明宇 ✓ | 张明宇 ✓ |
| varied-marginal | 张明宇 ✓ | 张明宇 ✓ | 张明宇 ✓ |

## 8　谁收到了蓝笔？

小林把蓝笔交给阿苏。阿苏把红笔交给小林。

目标人名为 **阿苏**。三格依次是 17、41、73 号种子。

| 模型 | 17 | 41 | 73 |
| --- | --- | --- | --- |
| main-soft | 给小林 | 阿苏把 | 阿苏把 |
| main-join | 小林把 | 阿苏把 | 阿苏把 |
| main-marginal | 阿苏把 | 林 | 小林把 |
| root-soft | 小林把 | 给小林 | 小林把 |
| root-join | 小林把 | 小林把 | 阿苏把 |
| root-marginal | 给阿苏 | 阿苏把 | 阿苏把 |
| branch-soft | 小林把 | 给小林 | 小林把 |
| branch-join | 阿苏把 | 笔交给 | 小林把 |
| branch-marginal | 阿 | 阿苏把 | 小林把 |
| varied-soft | 阿苏 ✓ | 阿苏把 | 阿苏 ✓ |
| varied-join | 阿苏 ✓ | 阿苏 ✓ | 阿苏 ✓ |
| varied-marginal | 阿苏 ✓ | 阿苏把 | 阿苏 ✓ |

## 9　Who did Maya help?

Maya helped Omar. Tina helped Maya.

目标人名为 **Omar**。三格依次是 17、41、73 号种子。

| 模型 | 17 | 41 | 73 |
| --- | --- | --- | --- |
| main-soft | Maya | Omar ✓ | Omar ✓ |
| main-join | Omar ✓ | Omar ✓ | Omar ✓ |
| main-marginal | Omar ✓ | Maya | Omar ✓ |
| root-soft | Omar ✓ | Omar ✓ | Omar ✓ |
| root-join | Omar ✓ | Omar ✓ | Omar ✓ |
| root-marginal | Omar ✓ | Omar ✓ | Omar ✓ |
| branch-soft | Omar ✓ | Tina | Omar ✓ |
| branch-join | Omar ✓ | Omar ✓ | Omar ✓ |
| branch-marginal | Omar ✓ | Omar ✓ | Omar ✓ |
| varied-soft | Omar ✓ | Omar ✓ | Omar ✓ |
| varied-join | Omar ✓ | Omar ✓ | Omar ✓ |
| varied-marginal | Omar ✓ | Omar ✓ | Omar ✓ |

## 10　Who did Maya help?

Omar was helped by Maya. Maya was helped by Tina.

目标人名为 **Omar**。三格依次是 17、41、73 号种子。

| 模型 | 17 | 41 | 73 |
| --- | --- | --- | --- |
| main-soft | Omar ✓ | Omar ✓ | Omar ✓ |
| main-join | Omar ✓ | Omar ✓ | Omar ✓ |
| main-marginal | Omar ✓ | Omar ✓ | Omar ✓ |
| root-soft | Omar ✓ | Omar ✓ | Omar ✓ |
| root-join | Omar ✓ | Omar ✓ | Omar ✓ |
| root-marginal | Omar ✓ | Omar ✓ | Omar ✓ |
| branch-soft | Omar ✓ | Omar ✓ | Omar ✓ |
| branch-join | Omar ✓ | Omar ✓ | Omar ✓ |
| branch-marginal | Omar ✓ | Omar ✓ | Omar ✓ |
| varied-soft | Omar ✓ | Tina | Omar ✓ |
| varied-join | Omar ✓ | Omar ✓ | Omar ✓ |
| varied-marginal | Omar ✓ | Omar ✓ | Omar ✓ |

## 11　Who did Maya help?

The person who helped Omar was Maya. The person who helped Maya was Tina.

目标人名为 **Omar**。三格依次是 17、41、73 号种子。

| 模型 | 17 | 41 | 73 |
| --- | --- | --- | --- |
| main-soft | Omar ✓ | Omar ✓ | Omar ✓ |
| main-join | Tina | Tina | Omar ✓ |
| main-marginal | Tina | The | Omar ✓ |
| root-soft | Omar ✓ | Tina | The person who |
| root-join | Omar was Maya | Omar ✓ | Omar ✓ |
| root-marginal | The person who | Omar ✓ | Omar ✓ |
| branch-soft | The person who | Tina | Omar ✓ |
| branch-join | The person who | Omar ✓ | Omar ✓ |
| branch-marginal | The person who | Omar ✓ | Omar ✓ |
| varied-soft | Omar ✓ | Omar ✓ | Omar ✓ |
| varied-join | Omar ✓ | Omar ✓ | Omar ✓ |
| varied-marginal | Omar ✓ | Omar ✓ | Omar ✓ |

## 12　Maya helped someone. Who did that person visit?

Maya helped Omar. Omar visited Zoe. Tina visited Omar.

目标人名为 **Zoe**。三格依次是 17、41、73 号种子。

| 模型 | 17 | 41 | 73 |
| --- | --- | --- | --- |
| main-soft | Omar → Omar | Omar → Zoe ✓ | Omar → Zoe ✓ |
| main-join | Omar → Zoe ✓ | Omar → Zoe ✓ | Omar → Zoe ✓ |
| main-marginal | Omar → Zoe ✓ | Omar → Maya | Omar → Zoe ✓ |
| root-soft | Omar → Zoe ✓ | Omar → Zoe ✓ | Omar → Zoe ✓ |
| root-join | Omar → Zoe ✓ | Omar → Zoe ✓ | Omar → Zoe ✓ |
| root-marginal | Omar → Zoe ✓ | Omar → Zoe ✓ | Omar → Zoe ✓ |
| branch-soft | Omar → Zoe ✓ | Omar → Zoe ✓ | Omar → Zoe ✓ |
| branch-join | Omar → Zoe ✓ | Omar → Zoe ✓ | Omar → Zoe ✓ |
| branch-marginal | Omar → Zoe ✓ | Omar → Zoe ✓ | Omar → Zoe ✓ |
| varied-soft | Omar → Zoe ✓ | Omar → Zoe ✓ | Omar → Zoe ✓ |
| varied-join | Omar → Zoe ✓ | Omar → Zoe ✓ | Omar → Zoe ✓ |
| varied-marginal | Omar → Zoe ✓ | Omar → Zoe ✓ | Omar → Zoe ✓ |

## 13　Who did the person Maya helped visit?

Maya helped Omar. Omar visited Zoe. Tina visited Omar.

目标人名为 **Zoe**。三格依次是 17、41、73 号种子。

| 模型 | 17 | 41 | 73 |
| --- | --- | --- | --- |
| main-soft | Maya | Omar | Omar |
| main-join | Omar | Zoe ✓ | Maya |
| main-marginal | Maya | Zoe ✓ | Zoe ✓ |
| root-soft | Omar | Omar | Omar |
| root-join | Omar | Omar | Omar |
| root-marginal | Omar | Omar | Omar |
| branch-soft | Omar | Omar | Omar |
| branch-join | Omar | Omar | Omar |
| branch-marginal | Omar | Omar | Omar |
| varied-soft | Omar | Omar | Omar |
| varied-join | Omar | Omar | Tina visited Omar |
| varied-marginal | Omar | Omar | Omar |

## 14　Maya invited someone. Who praised that person?

Maya invited Omar. Tina invited Maya. Omar praised Ben. Ava praised Omar.

目标人名为 **Ava**。三格依次是 17、41、73 号种子。

| 模型 | 17 | 41 | 73 |
| --- | --- | --- | --- |
| main-soft | Omar → Ava ✓ | Omar → Ava ✓ | Omar → Ava ✓ |
| main-join | Omar → Ava ✓ | Omar → Maya | Omar → Ava ✓ |
| main-marginal | Omar → Ava ✓ | Omar → Ava ✓ | Omar → Ava ✓ |
| root-soft | Omar → Ava ✓ | Omar → Ava ✓ | Omar → Ava ✓ |
| root-join | Omar → Ava ✓ | Omar → Ava ✓ | Omar → Ava ✓ |
| root-marginal | Omar → Ava ✓ | Omar → Ava ✓ | Omar → Ava ✓ |
| branch-soft | Omar → Ava ✓ | Omar → Ava ✓ | Omar → Ava ✓ |
| branch-join | Omar → Ava ✓ | Omar → Ava ✓ | Omar → Ava ✓ |
| branch-marginal | Omar → Ava ✓ | Omar → Ava ✓ | Omar → Ava ✓ |
| varied-soft | Omar → Ava ✓ | Omar → Ava ✓ | Omar → Ava ✓ |
| varied-join | Omar → Ava ✓ | Omar → Ava ✓ | Omar → Ava ✓ |
| varied-marginal | Omar → Ava ✓ | Omar → Ava ✓ | Omar → Ava ✓ |

## 15　Who lent Omar the blue pen?

Maya lent Omar a blue pen. Rita lent Omar a red pen.

目标人名为 **Maya**。三格依次是 17、41、73 号种子。

| 模型 | 17 | 41 | 73 |
| --- | --- | --- | --- |
| main-soft | Rita | Rita | Rita |
| main-join | lent Omar a | Rita | Rita |
| main-marginal | Maya ✓ | Rita | Rita |
| root-soft | a | Maya ✓ | Maya ✓ |
| root-join | Maya ✓ | Maya ✓ | Maya ✓ |
| root-marginal | Maya ✓ | a | Rita |
| branch-soft | a | a | Maya ✓ |
| branch-join | Maya lent Omar | Maya ✓ | a |
| branch-marginal | Maya ✓ | a | Maya ✓ |
| varied-soft | Maya lent Omar | Maya lent | Maya lent Omar |
| varied-join | Maya lent Omar | Rita | Maya lent Omar |
| varied-marginal | Maya ✓ | Rita | Maya lent Omar |

## 16　Who got the ticket from Alex?

Alex handed Rosa the ticket. Later Rosa called Yan.

目标人名为 **Rosa**。三格依次是 17、41、73 号种子。

| 模型 | 17 | 41 | 73 |
| --- | --- | --- | --- |
| main-soft | Yan | called | Rosa ✓ |
| main-join | Rosa ✓ | Rosa ✓ | Rosa ✓ |
| main-marginal | Rosa ✓ | Rosa ✓ | Rosa ✓ |
| root-soft | Rosa ✓ | Rosa ✓ | Rosa ✓ |
| root-join | Rosa ✓ | Alex | Rosa ✓ |
| root-marginal | Rosa ✓ | Rosa ✓ | Rosa ✓ |
| branch-soft | Rosa ✓ | Rosa ✓ | Rosa ✓ |
| branch-join | Rosa ✓ | Alex | Rosa ✓ |
| branch-marginal | Rosa ✓ | Rosa ✓ | Rosa ✓ |
| varied-soft | Rosa ✓ | Rosa ✓ | Rosa ✓ |
| varied-join | Rosa ✓ | Alex handed Rosa | Alex handed Rosa |
| varied-marginal | Rosa ✓ | Rosa ✓ | Rosa ✓ |
