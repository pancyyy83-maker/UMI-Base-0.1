# 语言验证与自由生成

原文、新文本、问答三列为 02 固定验证子集的中文 / 英文困惑度。使用 02 的 scoring.metrics 及初始验证分区。每个模型另有 256 个无名单提示，每次最多 24 个词元。只提正确候选和完整姓名均按去除标点和空白后的字符串判断。可能出现子串误命中。两问都只提正确候选才算一对。末列为在生成上限内自行停止的回答数。

| 模型 | 原文 | 新文本 | 问答 | 提及正确名 | 仅正确候选 | 成对 /128 | 整答等于姓名 | 结束 |
|---|---|---|---|---|---|---|---|---|
| [mix](../Logs/free/mix.json) | 31.11 / 59.72 | 10.28 / 14.82 | 8.27 / 12.17 | 15 | 7 | 0 | 0 | 81 |
| [short](../Logs/free/short.json) | 32.39 / 64.34 | 10.97 / 16.29 | 8.80 / 13.26 | 15 | 6 | 0 | 0 | 129 |
| [original-join-17](../Logs/free/original-join-17.json) | 45.60 / 98.12 | 14.54 / 24.17 | 11.28 / 19.44 | 0 | 0 | 0 | 0 | 74 |
| [original-join-41](../Logs/free/original-join-41.json) | 82.12 / 127.22 | 20.83 / 35.29 | 17.92 / 37.42 | 0 | 0 | 0 | 0 | 117 |
| [original-join-73](../Logs/free/original-join-73.json) | 40.35 / 85.06 | 12.87 / 20.79 | 10.33 / 17.38 | 7 | 6 | 0 | 0 | 58 |
| [direction-join-17](../Logs/free/direction-join-17.json) | 38.78 / 75.48 | 12.47 / 18.84 | 9.93 / 15.60 | 2 | 1 | 0 | 0 | 118 |
| [direction-join-41](../Logs/free/direction-join-41.json) | 49.24 / 89.77 | 14.50 / 21.94 | 12.35 / 19.36 | 0 | 0 | 0 | 0 | 71 |
| [direction-join-73](../Logs/free/direction-join-73.json) | 38.60 / 78.51 | 12.74 / 20.09 | 10.05 / 16.31 | 2 | 1 | 0 | 0 | 42 |

冻结读出的骨干继承 mix。训练结束核对九份骨干张量全部一致。对 join-17 重新计算六组语言验证值和 256 条生成，逐项与 mix 相同。

## 文件顺序中最先出现的中英文问题

保留所有模型的原输出，可能有截断、重复、乱码和答非所问。

### first · zh

今天，林春红邀请了银杏，雪东珍邀请了蓝松。随后，银杏表扬了风舟岩，蓝松表扬了秋柳东。雪东珍邀请了一个人。这个人又表扬了谁？

目标姓名为 秋柳东。

| 模型 | 真实输出 | 正常结束 |
|---|---|---|
| mix | 这个人的表扬确实很有趣。它们的表扬和表扬是非常重 | 否 |
| short | 雪东珍邀请了蓝松表扬，雪东珍邀请了红松表扬。 | 是 |
| original-join-17 | 小红色和红色是一种红色。 | 是 |
| original-join-41 | Thenet - | 是 |
| original-join-73 | Red, the "Red"" is the most popular and most popular. | 是 |
| direction-join-17 | 中国传统的民间传统，以中国传统的民间传统为中国传 | 否 |
| direction-join-41 | 截ist with the first time in the first season, he was the first person to make the first season with the first | 否 |
| direction-join-73 | "Red" is a "sun" of the "sun" of the "sun" of the | 否 |

### first · en

Today, Lipude invited June, Lubume invited Nora. Later, Nora praised Pelezo, June praised Sesuno. Lubume invited someone. Who did that person praise?

目标姓名为 Pelezo。

| 模型 | 真实输出 | 正常结束 |
|---|---|---|
| mix | Let's start with a few more questions. We can start by listening to the listening of the listening | 否 |
| short | Lubume invited Pelezo. | 是 |
| original-join-17 | Lubume was the first to have a lot of people. ↵ Lubume was the first to have a lot | 否 |
| original-join-41 | The revised version I simplified, ↵  ↵ The revised sentence conveys the same. ↵  ↵ The | 否 |
| original-join-73 | Lubume 1.Lub: 1.Lub: 1.Lub: 1.Lub: 1 | 否 |
| direction-join-17 | Let's start by using the Pelezo, which is a short-lived and popular choice. It is | 否 |
| direction-join-41 | Your name is a good choice. I can make mistakes and create a wide range of text. | 是 |
| direction-join-73 | Let's consider the "Peleian" of the "Peleian" of the "Peleian" | 否 |

### role · zh

今天，青竹帮助了风舟岩，风舟岩帮助了紫云。随后，紫云拜访了兰夜芳，青竹拜访了舟草白。风舟岩帮助了一个人。这个人又拜访了谁？

目标姓名为 兰夜芳。

| 模型 | 真实输出 | 正常结束 |
|---|---|---|
| mix | 青竹帮助了许多人，他们的旅行经历了多次的旅行。这 | 否 |
| short | 《海南经济学》是一部经典的中国古典文学作品，讲述 | 否 |
| original-join-17 | 目前，青竹是一个非常年轻的女性。 | 是 |
| original-join-41 | 您的理解了了了了了这种情况了吗？ | 是 |
| original-join-73 | 青竹是一种非常大的工具，它能够在大量生产过程中生 | 否 |
| direction-join-17 | Let's go to the park. | 是 |
| direction-join-41 | 兰州的时候，他们会在这里帮助你。 | 是 |
| direction-join-73 | 在那里，青竹在一个远处，人们在一个远处。在一个远 | 否 |

### role · en

Today, Purori visited June, Nora visited Purori. Later, June helped Supupu, Nora helped Sibati. Purori visited someone. Who did that person help?

目标姓名为 Supupu。

| 模型 | 真实输出 | 正常结束 |
|---|---|---|
| mix | Norway! Take a short break and a short break. | 是 |
| short | Norway! | 是 |
| original-join-17 | 青年 - Hirir - Hirir - Hirir - Hirir - Hirir - H | 否 |
| original-join-41 | 是的。是的是，是的是。这个功能够帮助帮助帮助帮助 | 否 |
| original-join-73 | 有一个叫“小生”的名字叫“小生”。 | 是 |
| direction-join-17 | That's a very popular day. | 是 |
| direction-join-41 | Their first made a few changes to improve the司法管理和司法管理。 | 是 |
| direction-join-73 | 青年时代的青年时代是青年时代的青年时代。青年时代 | 否 |

### passive · zh

今天，风舟岩被青竹帮助了，紫云被风舟岩帮助了。随后，紫云拜访了兰夜芳，青竹拜访了舟草白。风舟岩帮助了一个人。这个人又拜访了谁？

目标姓名为 兰夜芳。

| 模型 | 真实输出 | 正常结束 |
|---|---|---|
| mix | 这个人的名字是《海南大地震》。 | 是 |
| short | 《海洋》是一部经典的海洋科幻小说，讲述了海洋生物 | 否 |
| original-join-17 | Have a good idea! I can help with the next year. I can help with the next year. | 是 |
| original-join-41 | 您太客气了了了了了了了了了了了了了了我的智慧。 | 否 |
| original-join-73 | 在一个人的生死过程中，他们被青竹帮帮到了。当他们 | 否 |
| direction-join-17 | Let's go for a short time. | 是 |
| direction-join-41 | 兰州的时候，他们的信息可以帮助到那里。 | 是 |
| direction-join-73 | 在那里，青竹人在一个小时间里离开了几个小时。他们 | 否 |

### passive · en

Today, June was visited by Purori, Purori was visited by Nora. Later, June helped Supupu, Nora helped Sibati. Purori visited someone. Who did that person help?

目标姓名为 Supupu。

| 模型 | 真实输出 | 正常结束 |
|---|---|---|
| mix | Norvatha. | 是 |
| short | Roger. | 是 |
| original-join-17 | The first time the first time the first time the first time the first time was in the first time the first time was | 否 |
| original-join-41 | 很难完全解决问题。可以在一些情况下，如果你的情况 | 否 |
| original-join-73 | 青青青青青青青青的生活在生活中的生活中，主要是因 | 否 |
| direction-join-17 | Your name is the "Sibler" because the name is the "Sibler" because the name is | 否 |
| direction-join-41 | The first time the first time the second time the second time the second time the second time the second time the second time | 否 |
| direction-join-73 | 现代的主要是因为它是一种不同的文化和社会文化。 | 是 |

### verb · zh

今天，秋空珍邀请了晓霞，秋空珍拜访了江帆。随后，江帆表扬了和青江，晓霞表扬了秋柳东。秋空珍邀请了一个人。这个人又表扬了谁？

目标姓名为 秋柳东。

| 模型 | 真实输出 | 正常结束 |
|---|---|---|
| mix | 秋空珍邀请了青海，青海的青海和青海的青海和青海的 | 否 |
| short | “秋空珍邀请了青海，青海，青海，青海，青海，青海 | 否 |
| original-join-17 | 春天轻轻、风寒、风寒、风寒、风寒、风寒。 | 是 |
| original-join-41 | The revised ↵  ↵ I'mcraining a more concise and concise sent to convey the same. | 否 |
| original-join-73 |  died of the same age. | 是 |
| direction-join-17 | 中国民族文化的中国文化是中国文化的重要组成部分。 | 否 |
| direction-join-41 | 截止2020年第七次截止2020年截止2020年共有超过2000,截止2020 | 否 |
| direction-join-73 | "Imagine" is a "subbred" of the "subbred" of the | 否 |

### verb · en

Today, Lolise invited Dora, Lolise helped Mira. Later, Dora visited Ziremo, Mira visited Pilute. Lolise helped someone. Who did that person visit?

目标姓名为 Pilute。

| 模型 | 真实输出 | 正常结束 |
|---|---|---|
| mix | Lolise. | 是 |
| short | Lolise! | 是 |
| original-join-17 |  ↵ Lolise - The Hob: The Hob: The Hob: The Hob: The Hob | 否 |
| original-join-41 | Dora is a founding place where the process is processed and the process is processed. | 是 |
| original-join-73 | 原本是因为生活在人生的世界中，人生的世界是人生的 | 否 |
| direction-join-17 | Lolise:  ↵  ↵ - 家庭： 家庭是一个非常有名的家 | 否 |
| direction-join-41 | Lolise is a small bilingual language model. It was created by the Sony family. It was created | 否 |
| direction-join-73 | 没有人想要去。 | 是 |
