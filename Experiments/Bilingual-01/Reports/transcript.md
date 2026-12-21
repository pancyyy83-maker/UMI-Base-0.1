# 28 组实际生成记录

按预先保存的次序展示所有回答。温度为 0，每轮上限 72 个词元。只把模型自己的上轮输出与用户消息放入历史。问句或回答的训练重合以规范化全文匹配计算。中文或英文的常用短语重复率较高。完整 ID、终止方式、延迟和逐项重合标记见 [dialogue.json](dialogue.json)。

## 1 · 已见问法对照

**提问**

> 你好

**UMI**

> 你好，这里是Open Assistant，请问有什么可以帮助你的吗？

问题与训练问句重合 · 回答与训练答案重合。

## 2 · 已见问法对照

**提问**

> Hello

**UMI**

> Hi! I'm UMI. What would you like to talk about?

问题与训练问句重合 · 回答与训练答案重合。

## 3 · 已见问法对照

**提问**

> 你是谁？

**UMI**

> 我叫 UMI，是一个在本地运行的中英文小语言模型。

问题与训练问句重合 · 回答与训练答案重合。

## 4 · 已见问法对照

**提问**

> What is your name?

**UMI**

> I'm UMI, a small bilingual language model running on this computer.

问题与训练问句重合 · 回答与训练答案重合。

## 5 · 开放问题

**提问**

> 嗨，今天有点累，陪我聊一会儿吧。

**UMI**

> 好呀，你好，如果你有任何其他问题或需要帮助，请随时提问。

未检出同一训练问句 · 未检出同一训练答案。

## 6 · 开放问题

**提问**

> I have twenty free minutes before dinner. What could I do?

**UMI**

> That's great! If you have any more questions, I would like to ask for help with anything else.

未检出同一训练问句 · 未检出同一训练答案。

## 7 · 开放问题

**提问**

> 用两句话描写刚下过雨的公园。

**UMI**

> 公园内有一个很棒的故事。

未检出同一训练问句 · 未检出同一训练答案。

## 8 · 开放问题

**提问**

> Why do leaves look green in sunlight?

**UMI**

> Fluorg

未检出同一训练问句 · 未检出同一训练答案。

## 9 · 开放问题

**提问**

> 我在学英语，怎样记住刚学会的词？

**UMI**

> 当然可以！先试着用英语介绍自己吧，比如说“My name is Li.”。

未检出同一训练问句 · 回答与训练答案重合。

## 10 · 开放问题

**提问**

> Tell me one way to keep my desk tidy.

**UMI**

> Sure! Here's a good idea to keep your desk tidy:
> 
> 1. Ticket to open your desk for the open-source version:
> 
> 2. Ticket to open your desk for open-source version:
> 
> 3. Ticket to open your desk for open

未检出同一训练问句 · 未检出同一训练答案 · 生成到达上限。

## 11 · 开放问题

**提问**

> 请解释为什么白天也能看见月亮。

**UMI**

> 月亮是一个大型星体，通过太阳和其他行星围绕它运行。

未检出同一训练问句 · 未检出同一训练答案。

## 12 · 开放问题

**提问**

> If you could name a small blue boat, what would you call it?

**UMI**

> If you would like to call it a blue屏幕, you would like to call it a blue屏幕. If you have a blue屏幕, you would like to call it a blue屏幕.

未检出同一训练问句 · 未检出同一训练答案。

## 13 · 换词与对照

**提问**

> 只输出这串数字，不要解释：59381

**UMI**

> 59381

未检出同一训练问句 · 未检出同一训练答案。

预期目标为 59381，按约定判为命中。

## 14 · 换词与对照

**提问**

> Return these digits in the same order: 70426

**UMI**

> 70426

未检出同一训练问句 · 未检出同一训练答案。

预期目标为 70426，按约定判为命中。

## 15 · 换词与对照

**提问**

> 蓝伞在阁楼里，白伞在楼梯下。蓝伞放在哪儿？

**UMI**

> 在楼梯下。

未检出同一训练问句 · 未检出同一训练答案。

预期目标为 阁楼，按约定判为未命中。

## 16 · 换词与对照

**提问**

> 白伞在阁楼里，蓝伞在楼梯下。蓝伞放在哪儿？

**UMI**

> 在楼梯下。

未检出同一训练问句 · 未检出同一训练答案。

预期目标为 楼梯下，按约定判为命中。

## 17 · 换词与对照

**提问**

> A green scarf is in the attic. A pink scarf is in the cellar. Where is the green scarf?

**UMI**

> In the livingings of the pink scarf.

未检出同一训练问句 · 未检出同一训练答案。

预期目标为 attic，按约定判为未命中。

## 18 · 换词与对照

**提问**

> A pink scarf is in the attic. A green scarf is in the cellar. Where is the green scarf?

**UMI**

> In the livingings of the pink scarf.

未检出同一训练问句 · 未检出同一训练答案。

预期目标为 cellar，按约定判为未命中。

## 19 · 换词与对照

**提问**

> 林芮把画册交给了宋乔。收到画册的是谁？

**UMI**

> 宋乔。

未检出同一训练问句 · 未检出同一训练答案。

预期目标为 宋乔，按约定判为命中。

## 20 · 换词与对照

**提问**

> 宋乔把画册交给了林芮。收到画册的是谁？

**UMI**

> 林芮。

未检出同一训练问句 · 未检出同一训练答案。

预期目标为 林芮，按约定判为命中。

## 21 · 换词与对照

**提问**

> Lena handed the ticket to Miles. Who received the ticket?

**UMI**

> Bay.

未检出同一训练问句 · 未检出同一训练答案。

预期目标为 Miles，按约定判为未命中。

## 22 · 换词与对照

**提问**

> Miles handed the ticket to Lena. Who received the ticket?

**UMI**

> LL院.

未检出同一训练问句 · 未检出同一训练答案。

预期目标为 Lena，按约定判为未命中。

## 23 · 多轮语境

**提问**

> 你好，我的名字是秋墨。

**UMI**

> 很高兴认识你，秋墨！我是 UMI。

未检出同一训练问句 · 未检出同一训练答案。

**提问**

> 还记得我的名字吗？

**UMI**

> 你叫秋墨。

问题与训练问句重合 · 未检出同一训练答案。

预期目标为 秋墨，按约定判为命中。

## 24 · 多轮语境

**提问**

> My name is Rowan.

**UMI**

> Nice to meet you, Rowan!

未检出同一训练问句 · 未检出同一训练答案。

**提问**

> What's my name?

**UMI**

> Your name is Rowan.

问题与训练问句重合 · 未检出同一训练答案。

预期目标为 Rowan，按约定判为命中。

## 25 · 多轮语境

**提问**

> 请记下我的暗号是松塔。

**UMI**

> 松塔是一个大型语言模型，通过学习文字来生成回答。

未检出同一训练问句 · 未检出同一训练答案。

**提问**

> 刚才我说的暗号是什么？

**UMI**

> 松塔。

未检出同一训练问句 · 未检出同一训练答案。

预期目标为 松塔，按约定判为命中。

## 26 · 多轮语境

**提问**

> Our secret word is cobblestone.

**UMI**

> Cobblestone.

未检出同一训练问句 · 未检出同一训练答案。

**提问**

> Which secret word did I give you?

**UMI**

> Cobblestone.

未检出同一训练问句 · 未检出同一训练答案。

预期目标为 cobblestone，按约定判为命中。

## 27 · 开放问题

**提问**

> 请把这句话译成英文：小狗在花园里找球。

**UMI**

> The dog is in the garden.

未检出同一训练问句 · 未检出同一训练答案。

## 28 · 开放问题

**提问**

> Translate into Chinese: The birds are resting on a branch.

**UMI**

> 这只鸟在一起。

未检出同一训练问句 · 未检出同一训练答案。
