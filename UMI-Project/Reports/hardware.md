# 首轮训练硬件实测

检测于 2026-11-24 太平洋时间。命令输出与字节数见[硬件快照](hardware.json)。

| 项目 | 实测 |
|---|---|
| 操作系统 | Windows 11 25H2，build 26200.9974 |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU，计算能力 12.0，WDDM |
| 显存 | NVIDIA-SMI 8,151 MiB，快照时空闲 7,449 MiB。PyTorch 可见总量 8,546,484,224 字节，创建 CUDA 上下文后可用约 6.73 GiB |
| 驱动 | 577.05，驱动报告的 CUDA 兼容版本 12.9 |
| CUDA 环境 | PyTorch wheel 自带 CUDA 12.8，系统 `nvcc` 11.8。实测 GPU 矩阵乘法与反向传播通过，梯度有限 |
| Python / torch | 默认 Python 3.15.1 没有 torch。训练复用本机 Python 3.13.14、PyTorch 2.9.1+cu128，快照保留解释器文件名 |
| 系统内存 | 可用物理总量 31.43 GiB，快照时可用 14.07 GiB，由 Windows GlobalMemoryStatusEx 测量 |
| 训练磁盘 | 磁盘总量约 924.14 GiB，快照时可用约 220.58 GiB |

每次训练另计 CUDA 峰值和墙钟。空闲显存随其他桌面程序变化。
