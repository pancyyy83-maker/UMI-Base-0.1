# 英文原件、数据划分和分词

三本英文作品的 Project Gutenberg 官方目录均标为美国公有领域。下载使用英国镜像服务保存的 ibiblio 古腾堡主文库副本，原字节、书号及起止标记保留在 `raw/`，文件 SHA-256 记录在数据清单中。这三份人工维护的纯文本带书号起止行，独立随附的是项目官方网站源码发布的完整许可页。[数据清单](data_manifest.json) · [古腾堡完整许可](Project-Gutenberg-License.md) · [古腾堡许可原页](https://www.gutenberg.org/policy/license.html) · [镜像文库说明](https://www.gutenberg.org/help/mirroring.html)

| 书号和作者 | 书名 | 原件字节 | 正版目录及本次下载 |
|---|---|---:|---|
| 11 · Lewis Carroll | Alice’s Adventures in Wonderland | 151,191 | [古腾堡目录](https://www.gutenberg.org/ebooks/11) · [英国镜像 UTF-8 原件](https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/1/11/11-0.txt) |
| 12 · Lewis Carroll | Through the Looking-Glass | 172,776 | [古腾堡目录](https://www.gutenberg.org/ebooks/12) · [英国镜像 UTF-8 原件](https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/1/12/12-0.txt) |
| 55 · L. Frank Baum | The Wonderful Wizard of Oz | 217,558 | [古腾堡目录](https://www.gutenberg.org/ebooks/55) · [英国镜像 UTF-8 原件](https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/5/55/55-0.txt) |

正文按真实章首切分。页前目录、书名、章节号与标题、序言、插图占位和文件末尾标记均在分词文本之外。保留章内引号、段落、原来的排版换行和诗歌；统一换行符为 LF。第 12 号书的终章包含结尾诗。每章的书号、章名、源文件起止行、正文摘要和划分可直接查到。[章节记录](books/chapters.jsonl) · [清理与分词代码](../src/prepare_text.py)

每书按原序每六章分成一组，第 3 章进验证，第 5 章进测试，其余四章进训练。半量训练每组选两章；在此约束下使每本书的入选字节数尽量接近该书训练字节数的一半。全量训练 32 章，半量 16 章，验证和测试各 8 章。三个自然划分按章互斥，每本书都横跨训练与测试；该测试衡量同书未见章节的续写能力。三本作品来自两位作者，题材均为儿童幻想文学。

ByteLevel BPE 从半量的 16 章与 1,500 条受控训练原文拟合，共 1,516 份不同记录、362,289 个 UTF-8 字节。分词器版本为 Hugging Face tokenizers 0.23.3，保留 256 个字节、精确 1,024 项词表、不添加前导空格。仅 `text` 字段进入分词器；同一冻结分词器用于全部模型和所有划分。受控世界及公共评测材料的来源与划分见相应清单。[受控数据](control/manifest.json) · [分词器](tokens/tokenizer.json)

| 每份记录末尾含一个 EOS | 独立记录数 | token 数 |
|---|---:|---:|
| 自然全量训练 | 32 | 126,746 |
| 自然半量训练 | 16 | 62,297 |
| 自然验证 | 8 | 37,512 |
| 自然测试 | 8 | 30,774 |
| 受控全量训练 | 3,000 | 121,478 |
| 受控半量训练 | 1,500 | 60,729 |
| 受控验证 | 250 | 10,125 |

`.bin` 是无文件头的小端无符号 16 位 token 流。每份记录结束追加 `<eos>`（ID 1），`<pad>` 为 ID 0。数据清单的 `streams.<流名>.document_offsets` 给出各文档首位置及整个流的开区间末端，单位为 token。自然流另含顺序一致的 `document_ids`。数字 0 到 9 的 ID 依次为 17 到 26。

在项目根运行 `python -B src/prepare_text.py` 可从冻结原件及受控 JSONL 离线重建。该入口核对来源哈希，验证所有输入文本逐字解码、UTF-8 多语种与特殊字符往返、数字接在等号后仍为单 token。另次核验在独立进程重训了相同的词表，逐记录重新编码和核对了七个数据流的 SHA-256、EOS 与文档边界。冻结公共面板 5,760 条提示共 23,680 个候选逐一通过等号拼接检查，最长提示 98 token，含一个候选时 99 token。受控训练／验证的最长提示为 53 token，含答案、换行、EOS 的完整记录最长 56 token。[公共面板输入](panel/inputs.jsonl)
