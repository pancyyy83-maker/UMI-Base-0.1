# 历史原件定位

公开仓库提供历史文件清单和检查记录。原件另存。清单中的相对路径都从原始归档的根目录起算。三个阶段分别位于 `Phase-1/`、`Phase-2/` 和 `Phase-3/`。[研究索引](../Reports/history.md)附有分期审阅、缺件及局部结果的适用条件。`archive-files.csv` 附每份文件的路径、大小和 SHA-256；`archive-inspection.json` 附本轮的字节读取与 ZIP CRC 检查。

持有历史原件时，可从第一轮项目目录复核。以下示例假定原件目录名为 ARCHIVE_ROOT，生成的核对清单写入 archive-check/。

```sh
python -B src/archive_inventory.py ARCHIVE_ROOT archive-check
```
