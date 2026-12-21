# 同一故事在不同措辞下的实际答案

展示文件中第一对中文和第一对英文，按文件顺序取样。展示时省略名单和方括号，plain 条件的正文原本就没有括号。每格两个名字按题对顺序排列。

## role

> 今天，青竹帮助了风舟岩，风舟岩帮助了紫云。随后，紫云拜访了兰夜芳，青竹拜访了舟草白。风舟岩帮助了一个人。这个人又拜访了谁？

> 今天，风舟岩帮助了青竹，紫云帮助了风舟岩。随后，紫云拜访了兰夜芳，青竹拜访了舟草白。风舟岩帮助了一个人。这个人又拜访了谁？

| 条件 | 答案 |
|---|---|
| 正确答案 | 兰夜芳 / 舟草白 |
| fixed | 兰夜芳 / 兰夜芳 |
| prefix | 兰夜芳 / 舟草白 |
| original-join-17 | 兰夜芳 / 舟草白 |
| original-join-41 | 兰夜芳 / 舟草白 |
| original-join-73 | 兰夜芳 / 舟草白 |
| direction-join-17 | 兰夜芳 / 舟草白 |
| direction-join-41 | 兰夜芳 / 舟草白 |
| direction-join-73 | 兰夜芳 / 舟草白 |

> Today, Purori visited June, Nora visited Purori. Later, June helped Supupu, Nora helped Sibati. Purori visited someone. Who did that person help?

> Today, June visited Purori, Purori visited Nora. Later, June helped Supupu, Nora helped Sibati. Purori visited someone. Who did that person help?

| 条件 | 答案 |
|---|---|
| 正确答案 | Supupu / Sibati |
| fixed | Sibati / Sibati |
| prefix | Supupu / Sibati |
| original-join-17 | Supupu / Sibati |
| original-join-41 | Sibati / Sibati |
| original-join-73 | Purori / Purori |
| direction-join-17 | Supupu / Sibati |
| direction-join-41 | Supupu / Sibati |
| direction-join-73 | Purori / Purori |

## plain

> 今天，青竹帮助了风舟岩，风舟岩帮助了紫云。随后，紫云拜访了兰夜芳，青竹拜访了舟草白。风舟岩帮助了一个人。这个人又拜访了谁？

> 今天，风舟岩帮助了青竹，紫云帮助了风舟岩。随后，紫云拜访了兰夜芳，青竹拜访了舟草白。风舟岩帮助了一个人。这个人又拜访了谁？

| 条件 | 答案 |
|---|---|
| 正确答案 | 兰夜芳 / 舟草白 |
| fixed | 兰夜芳 / 兰夜芳 |
| prefix | 兰夜芳 / 舟草白 |
| original-join-17 | 兰夜芳 / 舟草白 |
| original-join-41 | 兰夜芳 / 舟草白 |
| original-join-73 | 兰夜芳 / 舟草白 |
| direction-join-17 | 兰夜芳 / 舟草白 |
| direction-join-41 | 兰夜芳 / 舟草白 |
| direction-join-73 | 兰夜芳 / 舟草白 |

> Today, Purori visited June, Nora visited Purori. Later, June helped Supupu, Nora helped Sibati. Purori visited someone. Who did that person help?

> Today, June visited Purori, Purori visited Nora. Later, June helped Supupu, Nora helped Sibati. Purori visited someone. Who did that person help?

| 条件 | 答案 |
|---|---|
| 正确答案 | Supupu / Sibati |
| fixed | Sibati / Sibati |
| prefix | Supupu / Sibati |
| original-join-17 | Sibati / Sibati |
| original-join-41 | Sibati / Sibati |
| original-join-73 | Purori / Supupu |
| direction-join-17 | Supupu / Sibati |
| direction-join-41 | Supupu / Sibati |
| direction-join-73 | Purori / Purori |

## passive

> 今天，风舟岩被青竹帮助了，紫云被风舟岩帮助了。随后，紫云拜访了兰夜芳，青竹拜访了舟草白。风舟岩帮助了一个人。这个人又拜访了谁？

> 今天，青竹被风舟岩帮助了，风舟岩被紫云帮助了。随后，紫云拜访了兰夜芳，青竹拜访了舟草白。风舟岩帮助了一个人。这个人又拜访了谁？

| 条件 | 答案 |
|---|---|
| 正确答案 | 兰夜芳 / 舟草白 |
| fixed | 兰夜芳 / 兰夜芳 |
| prefix | 舟草白 / 兰夜芳 |
| original-join-17 | 舟草白 / 兰夜芳 |
| original-join-41 | 舟草白 / 舟草白 |
| original-join-73 | 舟草白 / 兰夜芳 |
| direction-join-17 | 舟草白 / 兰夜芳 |
| direction-join-41 | 舟草白 / 兰夜芳 |
| direction-join-73 | 舟草白 / 兰夜芳 |

> Today, June was visited by Purori, Purori was visited by Nora. Later, June helped Supupu, Nora helped Sibati. Purori visited someone. Who did that person help?

> Today, Purori was visited by June, Nora was visited by Purori. Later, June helped Supupu, Nora helped Sibati. Purori visited someone. Who did that person help?

| 条件 | 答案 |
|---|---|
| 正确答案 | Supupu / Sibati |
| fixed | Sibati / Sibati |
| prefix | Sibati / Supupu |
| original-join-17 | Sibati / Sibati |
| original-join-41 | Sibati / Sibati |
| original-join-73 | Purori / Purori |
| direction-join-17 | Sibati / Supupu |
| direction-join-41 | Sibati / Supupu |
| direction-join-73 | Sibati / Sibati |

## verb

> 今天，秋空珍邀请了晓霞，秋空珍拜访了江帆。随后，江帆表扬了和青江，晓霞表扬了秋柳东。秋空珍邀请了一个人。这个人又表扬了谁？

> 今天，秋空珍拜访了晓霞，秋空珍邀请了江帆。随后，江帆表扬了和青江，晓霞表扬了秋柳东。秋空珍邀请了一个人。这个人又表扬了谁？

| 条件 | 答案 |
|---|---|
| 正确答案 | 秋柳东 / 和青江 |
| fixed | 秋柳东 / 秋柳东 |
| prefix | 秋柳东 / 秋柳东 |
| original-join-17 | 和青江 / 秋柳东 |
| original-join-41 | 秋柳东 / 秋柳东 |
| original-join-73 | 和青江 / 秋柳东 |
| direction-join-17 | 和青江 / 和青江 |
| direction-join-41 | 秋柳东 / 和青江 |
| direction-join-73 | 和青江 / 秋柳东 |

> Today, Lolise invited Dora, Lolise helped Mira. Later, Dora visited Ziremo, Mira visited Pilute. Lolise helped someone. Who did that person visit?

> Today, Lolise helped Dora, Lolise invited Mira. Later, Dora visited Ziremo, Mira visited Pilute. Lolise helped someone. Who did that person visit?

| 条件 | 答案 |
|---|---|
| 正确答案 | Pilute / Ziremo |
| fixed | Ziremo / Ziremo |
| prefix | Ziremo / Ziremo |
| original-join-17 | Ziremo / Ziremo |
| original-join-41 | Ziremo / Pilute |
| original-join-73 | Ziremo / Ziremo |
| direction-join-17 | Ziremo / Pilute |
| direction-join-41 | Pilute / Ziremo |
| direction-join-73 | Lolise / Lolise |

## direct

> 安柳水邀请了沙平晨，空安雨表扬了舟海清。谁邀请了别人？

> 空安雨邀请了沙平晨，安柳水表扬了舟海清。谁邀请了别人？

| 条件 | 答案 |
|---|---|
| 正确答案 | 安柳水 / 空安雨 |
| fixed | 舟海清 / 舟海清 |
| prefix | 舟海清 / 舟海清 |
| original-join-17 | 安柳水 / 空安雨 |
| original-join-41 | 安柳水 / 空安雨 |
| original-join-73 | 安柳水 / 空安雨 |
| direction-join-17 | 安柳水 / 安柳水 |
| direction-join-41 | 安柳水 / 空安雨 |
| direction-join-73 | 安柳水 / 空安雨 |

> Supupu praised Pelezo, and Lubala invited Vonoka. Who praised someone?

> Lubala praised Pelezo, and Supupu invited Vonoka. Who praised someone?

| 条件 | 答案 |
|---|---|
| 正确答案 | Supupu / Lubala |
| fixed | Vonoka / Vonoka |
| prefix | Vonoka / Vonoka |
| original-join-17 | Supupu / Lubala |
| original-join-41 | Supupu / Lubala |
| original-join-73 | Supupu / Lubala |
| direction-join-17 | Supupu / Lubala |
| direction-join-41 | Lubala / Supupu |
| direction-join-73 | Supupu / Lubala |

## first

> 今天，林春红邀请了银杏，雪东珍邀请了蓝松。随后，银杏表扬了风舟岩，蓝松表扬了秋柳东。雪东珍邀请了一个人。这个人又表扬了谁？

> 今天，林春红邀请了蓝松，雪东珍邀请了银杏。随后，银杏表扬了风舟岩，蓝松表扬了秋柳东。雪东珍邀请了一个人。这个人又表扬了谁？

| 条件 | 答案 |
|---|---|
| 正确答案 | 秋柳东 / 风舟岩 |
| fixed | 秋柳东 / 风舟岩 |
| prefix | 秋柳东 / 风舟岩 |
| original-join-17 | 秋柳东 / 风舟岩 |
| original-join-41 | 秋柳东 / 风舟岩 |
| original-join-73 | 秋柳东 / 风舟岩 |
| direction-join-17 | 秋柳东 / 风舟岩 |
| direction-join-41 | 秋柳东 / 风舟岩 |
| direction-join-73 | 秋柳东 / 风舟岩 |

> Today, Lipude invited June, Lubume invited Nora. Later, Nora praised Pelezo, June praised Sesuno. Lubume invited someone. Who did that person praise?

> Today, Lipude invited Nora, Lubume invited June. Later, Nora praised Pelezo, June praised Sesuno. Lubume invited someone. Who did that person praise?

| 条件 | 答案 |
|---|---|
| 正确答案 | Pelezo / Sesuno |
| fixed | Pelezo / Sesuno |
| prefix | Pelezo / Sesuno |
| original-join-17 | Pelezo / Sesuno |
| original-join-41 | Pelezo / Sesuno |
| original-join-73 | Pelezo / Sesuno |
| direction-join-17 | Pelezo / Sesuno |
| direction-join-41 | Pelezo / Sesuno |
| direction-join-73 | Pelezo / Sesuno |

## second

> 今天，岩城银邀请了紫云，和青江邀请了青竹。随后，青竹表扬了舟和日，紫云表扬了风珍清。岩城银邀请了一个人。这个人又表扬了谁？

> 今天，岩城银邀请了紫云，和青江邀请了青竹。随后，青竹表扬了风珍清，紫云表扬了舟和日。岩城银邀请了一个人。这个人又表扬了谁？

| 条件 | 答案 |
|---|---|
| 正确答案 | 风珍清 / 舟和日 |
| fixed | 风珍清 / 舟和日 |
| prefix | 风珍清 / 舟和日 |
| original-join-17 | 风珍清 / 舟和日 |
| original-join-41 | 风珍清 / 舟和日 |
| original-join-73 | 风珍清 / 舟和日 |
| direction-join-17 | 风珍清 / 舟和日 |
| direction-join-41 | 风珍清 / 舟和日 |
| direction-join-73 | 风珍清 / 舟和日 |

> Today, Sibati helped Nora, Vadura helped June. Later, Nora visited Nivote, June visited Ziremo. Sibati helped someone. Who did that person visit?

> Today, Sibati helped Nora, Vadura helped June. Later, Nora visited Ziremo, June visited Nivote. Sibati helped someone. Who did that person visit?

| 条件 | 答案 |
|---|---|
| 正确答案 | Nivote / Ziremo |
| fixed | Nivote / Ziremo |
| prefix | Nivote / Ziremo |
| original-join-17 | Nivote / Ziremo |
| original-join-41 | Nivote / Ziremo |
| original-join-73 | Vadura / Vadura |
| direction-join-17 | Nivote / Ziremo |
| direction-join-41 | Nivote / Ziremo |
| direction-join-73 | Vadura / Vadura |

