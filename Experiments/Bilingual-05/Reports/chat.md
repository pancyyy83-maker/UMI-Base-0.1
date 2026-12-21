# 不经过关系提取的对话实测

用 02 的本地聊天服务、同一套页面和消息格式，分别加载 mix 和 short。温度为零，每题最多 48 个新词元。每组单独开始，第二轮带上模型自己的前一轮回答。以下为逐条实测，只观察现有能力。两套权重均早于 05。

只在本机回环地址临时启动。自动核对首页、脚本、样式、服务信息、流式回答和历史轮数，测试结束后关闭。没有浏览器画面或人工交互测试。

逐条扫描两个项目的训练文档、问答、课程和短答材料，按 NFKC、大小写与标点空白归一后检查整句是否为子串。有命中的问题序号从 1 起算，结果为 []。这不排除近义模板、局部重叠或记住常见答案。[扫描明细、原始输出和词元](chat.json)

mix 自行结束 12/12，平均重复四词元比例 15.28%。不足四个词元按零计，短而错误的回答同样可能没有重复。

short 自行结束 12/12，平均重复四词元比例 2.72%。不足四个词元按零计，短而错误的回答同样可能没有重复。

## 1　我把紫色卡片放进了松木盒。只回答“记好了”。

mix 生成

> 很高兴认识你，我会回答“松木盒”的问题。

short 生成

> “记好了，记好了”。

## 2　刚才我把什么颜色的卡片放进松木盒了？只说颜色。

mix 生成

> 松木盒是一种常见的颜色，它能吸收一部分光，反射较多的光。

short 生成

> “松木盒”是指将松木盒放进松木盒，并在松木盒中放进松木盒。

## 3　只抄写下列代号，不加标点。松河九七

mix 生成

> 松河九七是一个标点，标点是标点。

short 生成

> 松河九七

## 4　方欣买了八支铅笔，送给同桌三支。还剩几支？只答数字。

mix 生成

> 八支铅笔是一种用于书写文字的书写文字，它可以记录文字的内容和文字的内容。

short 生成

> 方欣买了一支铅笔，送给同桌三支铅笔。

## 5　晾在阳台上的湿毛巾为什么会慢慢变干？用一句话回答。

mix 生成

> 晾在阳台上的湿毛巾是一种常见的有效方法。它能帮助你保持湿毛巾的清洁，并且保持湿毛巾的清洁。

short 生成

> 晾干是一种常见的干毛巾，通常是用来保持干燥和干燥。

## 6　白云把车票递给韩青，韩青又把它交给了吕星。车票最后在谁手里？

mix 生成

> 在韩青。

short 生成

> 在韩青。

## 7　I stored a bronze whistle in the cedar box. Reply only with noted.

mix 生成

> The cedar whistle is a classic of a rose. It's a classic of a rose. It's a classic of a rose.

short 生成

> That's a great idea. What would you like to talk about?

## 8　What did I put in the cedar box just now? Give only the object.

mix 生成

> The cedar box is a classic of a rose. It's a classic of a rose. It's a classic of a rose.

short 生成

> You could take a walk, listen to the object, or even the object.

## 9　Copy the label LumaQ47 exactly without adding punctuation or spaces.

mix 生成

> LumaQ47 is a type of computer that is used to solve problems. It is a type of computer that is used to solve problems.

short 生成

> LumaQ47 is a way to make a language more precise and easier to read.

## 10　Zoe picked nine plums and gave four to Ivo. How many plums does Zoe have left? Answer with one digit.

mix 生成

> Zoe has four plums left.

short 生成

> Zoe has four plums left.

## 11　Why does a wet scarf dry on a breezy balcony? Explain in one sentence.

mix 生成

> A wet scarf dry is a dry scarf dry. It is a dry scarf dry that is dry and dry. It is a dry scarf dry.

short 生成

> Soft winds blow, little seeds grow. A dry scarf growls, and a dry scarf growls growls.

## 12　Nia passed the red ticket to Jude. Jude then handed it to Levi. Who has the ticket at the end?

mix 生成

> Levi.

short 生成

> Levi.

