# 打开真实输出

各组固定展示第一道中文和第一道英文，保留原始生成文本。mix 和 short 最多生成 24 个词元，末尾可能截断。提取器输出为从正文中的连续片段复制。


## direct · zh

唐海秋被于露瑶邀请了。高静晓被田欣逸邀请了。韩航可表扬了于露瑶。韩航可被田欣逸表扬了。陈夏远邀请了田欣逸。韩晓安邀请了于露瑶。

谁表扬了韩航可？

正确答案为 田欣逸。

| 系统 | 输出 |
| --- | --- |
| mix | 韩航可以表扬他们的田欣逸，他们的田欣逸和田欣逸的 |
| short | 韩航的田欣逸表扬了韩航的田欣逸，他们的田欣逸表扬 |
| soft-17 | 田欣逸 |
| join-17 | 田欣逸 |
| join-41 | 田欣逸 |
| join-73 | 田欣逸 |
| marginal-17 | 田欣逸 |

## direct · en

Topige was helped by Buzumi. Buzumi was visited by Humeru. Laruti was visited by Taposu. Laruti visited Volili. Topige helped Laruti. Buzumi visited Kutaga.

Who helped Topige?

正确答案为 Buzumi。

| 系统 | 输出 |
| --- | --- |
| mix | Greenige. |
| short | Taposu. |
| soft-17 | Buzumi |
| join-17 | Buzumi |
| join-41 | Buzumi |
| join-73 | Buzumi |
| marginal-17 | Buzumi |

## active · zh

于露瑶邀请了唐海秋。田欣逸邀请了高静晓。韩航可表扬了于露瑶。田欣逸表扬了韩航可。陈夏远邀请了田欣逸。韩晓安邀请了于露瑶。

有个人表扬了韩航可。谁又邀请了这个人？

正确答案为 陈夏远。

| 系统 | 输出 |
| --- | --- |
| mix | 田欣逸邀请了韩航，他们邀请了韩航。他们邀请了韩航 |
| short | 田欣逸邀请了韩航，他们的表扬是韩航的代表。 |
| soft-17 | 陈夏远 |
| join-17 | 陈夏远 |
| join-41 | 陈夏远 |
| join-73 | 陈夏远 |
| marginal-17 | 陈夏远 |

## active · en

Buzumi helped Topige. Humeru visited Buzumi. Taposu visited Laruti. Laruti visited Volili. Topige helped Laruti. Buzumi visited Kutaga.

Someone helped Topige. Who visited that person?

正确答案为 Humeru。

| 系统 | 输出 |
| --- | --- |
| mix | Taposu. Taposu. Taposu. Taposu. Taposu |
| short | Taposu. Taposu. Taposu. Taposu. Taposu |
| soft-17 | Buzumi |
| join-17 | Humeru |
| join-41 | Buzumi |
| join-73 | Buzumi |
| marginal-17 | Laruti |

## passive · zh

唐海秋被于露瑶邀请了。高静晓被田欣逸邀请了。于露瑶被韩航可表扬了。韩航可被田欣逸表扬了。田欣逸被陈夏远邀请了。于露瑶被韩晓安邀请了。

有个人表扬了韩航可。谁又邀请了这个人？

正确答案为 陈夏远。

| 系统 | 输出 |
| --- | --- |
| mix | 韩航的韩航确实是一个非常受欢迎的韩国国家航空公司 |
| short | 韩航的韩航是韩国的首都。 |
| soft-17 | 于露瑶 |
| join-17 | 陈夏远 |
| join-41 | 陈夏远 |
| join-73 | 陈夏远 |
| marginal-17 | 韩晓安 |

## passive · en

Topige was helped by Buzumi. Buzumi was visited by Humeru. Laruti was visited by Taposu. Volili was visited by Laruti. Laruti was helped by Topige. Kutaga was visited by Buzumi.

Someone helped Topige. Who visited that person?

正确答案为 Humeru。

| 系统 | 输出 |
| --- | --- |
| mix | Greenige.org.org.org.org.org.org.or |
| short | Orange toaders are: ↵ Orange toaders are: ↵ Orange toaders are: ↵  |
| soft-17 | Buzumi |
| join-17 | Taposu |
| join-41 | Humeru |
| join-73 | Buzumi |
| marginal-17 | Taposu |

## mixed · zh

唐海秋被于露瑶邀请了。高静晓被田欣逸邀请了。韩航可表扬了于露瑶。韩航可被田欣逸表扬了。陈夏远邀请了田欣逸。韩晓安邀请了于露瑶。

有个人表扬了韩航可。谁又邀请了这个人？

正确答案为 陈夏远。

| 系统 | 输出 |
| --- | --- |
| mix | 韩航可以在田欣逸的田欣逸的田欣逸的田欣逸的田欣逸 |
| short | 韩航的田欣逸是韩国的首席华人。 |
| soft-17 | 于露瑶 |
| join-17 | 陈夏远 |
| join-41 | 陈夏远 |
| join-73 | 田欣逸 |
| marginal-17 | 陈夏远 |

## mixed · en

Topige was helped by Buzumi. Buzumi was visited by Humeru. Laruti was visited by Taposu. Laruti visited Volili. Topige helped Laruti. Buzumi visited Kutaga.

Someone helped Topige. Who visited that person?

正确答案为 Humeru。

| 系统 | 输出 |
| --- | --- |
| mix | Greenige. |
| short | Taposu. |
| soft-17 | Buzumi |
| join-17 | Taposu |
| join-41 | Humeru |
| join-73 | Laruti |
| marginal-17 | Laruti |

## cleft · zh

邀请了唐海秋的人是于露瑶。邀请了高静晓的人是田欣逸。表扬了于露瑶的人是韩航可。表扬了韩航可的人是田欣逸。邀请了田欣逸的人是陈夏远。邀请了于露瑶的人是韩晓安。

有个人表扬了韩航可。谁又邀请了这个人？

正确答案为 陈夏远。

| 系统 | 输出 |
| --- | --- |
| mix | 韩航的人是韩国的韩国人，他们的名字是韩国人。他们 |
| short | 《韩航可以说是韩航可以说是韩航。韩航的人是韩航的 |
| soft-17 | 于露瑶 |
| join-17 | 于露瑶 |
| join-41 | 田欣逸 |
| join-73 | 于露瑶 |
| marginal-17 | 高静晓 |

## cleft · en

The person who helped Topige was Buzumi. The person who visited Buzumi was Humeru. The person who visited Laruti was Taposu. The person who visited Volili was Laruti. The person who helped Laruti was Topige. The person who visited Kutaga was Buzumi.

Someone helped Topige. Who visited that person?

正确答案为 Humeru。

| 系统 | 输出 |
| --- | --- |
| mix | The person who visit to the person who visit to the person who visit to the person who visit to the person who visit |
| short | The person who visit the person who visit the person who visit the person who visit the person who visit the person who visit |
| soft-17 | Buzumi |
| join-17 | Kutaga was Buzumi |
| join-41 | Buzumi |
| join-73 | Buzumi |
| marginal-17 | Buzumi |

## object · zh

于露瑶邀请的人是唐海秋。田欣逸邀请的人是高静晓。韩航可表扬的人是于露瑶。田欣逸表扬的人是韩航可。陈夏远邀请的人是田欣逸。韩晓安邀请的人是于露瑶。

有个人表扬了韩航可。谁又邀请了这个人？

正确答案为 陈夏远。

| 系统 | 输出 |
| --- | --- |
| mix | 田欣逸邀请的人是韩航，他们的名字是韩航。他们的名 |
| short | 田欣逸是一个在韩国的首席华盛顿大学。 |
| soft-17 | 于露瑶 |
| join-17 | 于露瑶 |
| join-41 | 于露瑶 |
| join-73 | 于露瑶 |
| marginal-17 | 于露瑶 |

## object · en

The person Buzumi helped was Topige. The person Humeru visited was Buzumi. The person Taposu visited was Laruti. The person Laruti visited was Volili. The person Topige helped was Laruti. The person Buzumi visited was Kutaga.

Someone helped Topige. Who visited that person?

正确答案为 Humeru。

| 系统 | 输出 |
| --- | --- |
| mix | The person忙碌的生活习惯是一种很好的方式。你可以尝试 |
| short | The person忙碌的名字是“Taposu”。 |
| soft-17 | Taposu |
| join-17 | The person Taposu |
| join-41 | Humeru |
| join-73 | person Laruti |
| marginal-17 | Humeru |

## verbs · zh

于露瑶被唐海秋邀请了。田欣逸被高静晓邀请了。于露瑶表扬了韩航可。韩航可被田欣逸帮助了。陈夏远拜访了田欣逸。韩晓安拜访了于露瑶。

有个人表扬了韩航可。谁又邀请了这个人？

正确答案为 唐海秋。

| 系统 | 输出 |
| --- | --- |
| mix | 韩航的高静晓邀请了韩航，他们的工作人员和他们的工 |
| short | 田欣逸在韩航的许多公司都在这里。 |
| soft-17 | 唐海秋 |
| join-17 | 唐海秋 |
| join-41 | 高静晓 |
| join-73 | 唐海秋 |
| marginal-17 | 高静晓 |

## verbs · en

Topige was invited by Buzumi. Buzumi was praised by Humeru. Laruti was praised by Taposu. Volili visited Laruti. Laruti helped Topige. Kutaga visited Buzumi.

Someone helped Topige. Who visited that person?

正确答案为 Volili。

| 系统 | 输出 |
| --- | --- |
| mix | Orange toasted the car. |
| short | Orange totals are the largest of the world's largest, with a population of about 2,000,000 |
| soft-17 | Kutaga |
| join-17 | Kutaga |
| join-41 | Volili |
| join-73 | Kutaga |
| marginal-17 | Kutaga |

## length · zh

沈阳表扬了于瑶。顾然表扬了周瑶。顾然被于宁表扬了。于瑶表扬了田莹。于瑶被秦婉邀请了。秦婉被顾然邀请了。

有个人邀请了秦婉。谁又表扬了这个人？

正确答案为 于宁。

| 系统 | 输出 |
| --- | --- |
| mix | “瑶”是指在瑶表扬的过程中，秦婉和周瑶的 |
| short | 《周瑶传》是一部经典的小说，讲述了周瑶在《周 |
| soft-17 | 顾然表 |
| join-17 | 顾然表 |
| join-41 | 顾然被 |
| join-73 | 被于宁 |
| marginal-17 | 顾然表 |

## length · en

Rama Ripa was helped by Buko Selu. Voje Jode helped Buko Selu. Bime Valu helped Bube Rujo. Bime Valu was helped by Viju Sedo. Bime Valu was visited by Fomi Nate. Buko Selu visited Fomi Nate.

Someone visited Fomi Nate. Who helped that person?

正确答案为 Voje Jode。

| 系统 | 输出 |
| --- | --- |
| mix | Bime Valu. Bime Valu. Bime Valu. Bime Valu. Bime Valu |
| short | Bime Valu. |
| soft-17 | Viju |
| join-17 | Jode |
| join-41 | Voje |
| join-73 | Buko Selu |
| marginal-17 | Viju |

## nested · zh

唐海秋被于露瑶邀请了。高静晓被田欣逸邀请了。韩航可表扬了于露瑶。韩航可被田欣逸表扬了。陈夏远邀请了田欣逸。韩晓安邀请了于露瑶。

谁邀请了表扬了韩航可的人？

正确答案为 陈夏远。

| 系统 | 输出 |
| --- | --- |
| mix | 韩航可以邀请韩航和韩航的人，他们的邀请了韩航。韩 |
| short | 韩航的韩航是韩国首尔的首尔。 |
| soft-17 | 于露瑶 |
| join-17 | 田欣逸 |
| join-41 | 田欣逸 |
| join-73 | 田欣逸 |
| marginal-17 | 于露瑶 |

## nested · en

Topige was helped by Buzumi. Buzumi was visited by Humeru. Laruti was visited by Taposu. Laruti visited Volili. Topige helped Laruti. Buzumi visited Kutaga.

Who visited the person who helped Topige?

正确答案为 Humeru。

| 系统 | 输出 |
| --- | --- |
| mix | Greenige. |
| short | Taposu. |
| soft-17 | Topige |
| join-17 | Buzumi |
| join-41 | Buzumi |
| join-73 | Buzumi |
| marginal-17 | Buzumi |

## noise · zh

随后，唐海秋被于露瑶邀请了。据说，高静晓被田欣逸邀请了。随后，韩航可表扬了于露瑶。昨天，韩航可被田欣逸表扬了。据说，陈夏远邀请了田欣逸。昨天，韩晓安邀请了于露瑶。

有个人表扬了韩航可。谁又邀请了这个人？

正确答案为 陈夏远。

| 系统 | 输出 |
| --- | --- |
| mix | 韩航的“韩航”是韩航的一个重要组成部分，其中一个 |
| short | 唐海秋在《大唐海报》上说，高静晓被田欣逸邀请了， |
| soft-17 | 田欣逸 |
| join-17 | 田欣逸 |
| join-41 | 陈夏远 |
| join-73 | 田欣逸 |
| marginal-17 | 于露瑶 |

## noise · en

Later, Topige was helped by Buzumi. Yesterday, Buzumi was visited by Humeru. Reportedly, Laruti was visited by Taposu. Reportedly, Laruti visited Volili. Later, Topige helped Laruti. Yesterday, Buzumi visited Kutaga.

Someone helped Topige. Who visited that person?

正确答案为 Humeru。

| 系统 | 输出 |
| --- | --- |
| mix | Noruti is the most important part of the world. It is the most important part of the world. It |
| short | Taposu. |
| soft-17 | Yesterday |
| join-17 | Humeru |
| join-41 | Humeru |
| join-73 | Yesterday, Buzumi |
| marginal-17 | Laruti |
