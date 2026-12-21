# 按题对配对的增益

join 减对照，以百分点计。三个种子先对同题求均值，再在面板内有放回抽 160 对，共 5000 次，固定随机种子 25461，列出 2.5% 和 97.5% 分位。区间仅描述固定模型和本分布，未修正多重比较，不估计未来初始化、动词或模板的变动。是否通过按预先写定的三个对照共同判断。prefix 和 cut 为额外诊断，不替换主对照。

| 训练 | 题型 | 对照 | 17 | 41 | 73 | 平均 | 区间 | 单项达标 |
|---|---|---|---|---|---|---|---|---|
| original | first | original-local | +98.1 | +100.0 | +75.6 | +91.2 | +88.8 至 +93.5 | 是 |
| original | first | original-marginal | +97.5 | +98.8 | +76.9 | +91.0 | +88.3 至 +93.5 | 是 |
| original | first | fixed | +0.0 | +0.0 | -21.9 | -7.3 | -9.4 至 -5.2 | 否 |
| original | first | prefix | +0.0 | +0.0 | -21.9 | -7.3 | -9.4 至 -5.2 | 否 |
| original | first | cut-original | +100.0 | +100.0 | +77.5 | +92.5 | +90.2 至 +94.6 | 是 |
| original | second | original-local | +73.1 | +75.0 | +38.1 | +62.1 | +57.7 至 +66.5 | 是 |
| original | second | original-marginal | +73.1 | +81.9 | +46.9 | +67.3 | +62.9 至 +71.7 | 是 |
| original | second | fixed | +0.0 | +0.0 | -21.9 | -7.3 | -9.4 至 -5.2 | 否 |
| original | second | prefix | +0.0 | +0.0 | -21.9 | -7.3 | -9.4 至 -5.2 | 否 |
| original | second | cut-original | +70.6 | +60.0 | +54.4 | +61.7 | +57.1 至 +66.2 | 是 |
| direction | role | direction-local | +90.6 | +86.2 | +65.0 | +80.6 | +76.9 至 +84.2 | 是 |
| direction | role | direction-marginal | +49.4 | +26.2 | +70.6 | +48.8 | +44.6 至 +52.9 | 是 |
| direction | role | fixed | +100.0 | +100.0 | +72.5 | +90.8 | +88.5 至 +93.1 | 是 |
| direction | role | prefix | +0.0 | +0.0 | -27.5 | -9.2 | -11.5 至 -6.9 | 否 |
| direction | role | cut-direction | +98.8 | +98.1 | +71.9 | +89.6 | +86.9 至 +92.3 | 是 |
| direction | plain | direction-local | +88.1 | +85.0 | +79.4 | +84.2 | +80.8 至 +87.5 | 是 |
| direction | plain | direction-marginal | +71.2 | +25.6 | +85.0 | +60.6 | +55.4 至 +65.6 | 是 |
| direction | plain | fixed | +88.8 | +86.2 | +86.2 | +87.1 | +84.0 至 +90.0 | 是 |
| direction | plain | prefix | -11.2 | -13.8 | -13.8 | -12.9 | -16.0 至 -10.0 | 否 |
| direction | plain | cut-direction | +87.5 | +85.0 | +84.4 | +85.6 | +82.5 至 +88.8 | 是 |
| direction | passive | direction-local | -1.9 | +0.0 | -3.1 | -1.7 | -2.9 至 -0.6 | 否 |
| direction | passive | direction-marginal | -1.9 | +0.0 | -4.4 | -2.1 | -3.5 至 -0.8 | 否 |
| direction | passive | fixed | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 至 +0.0 | 否 |
| direction | passive | prefix | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 至 +0.0 | 否 |
| direction | passive | cut-direction | -1.9 | -1.2 | -1.9 | -1.7 | -2.9 至 -0.6 | 否 |
| direction | verb | direction-local | +44.4 | +33.1 | +8.1 | +28.5 | +25.6 至 +31.5 | 是 |
| direction | verb | direction-marginal | +41.9 | +33.1 | +10.0 | +28.3 | +25.6 至 +31.0 | 是 |
| direction | verb | fixed | +46.2 | +36.2 | +11.2 | +31.2 | +28.7 至 +33.8 | 是 |
| direction | verb | prefix | +46.2 | +36.2 | +11.2 | +31.2 | +28.7 至 +33.8 | 是 |
| direction | verb | cut-direction | +43.1 | +32.5 | +11.2 | +29.0 | +26.2 至 +31.7 | 是 |
