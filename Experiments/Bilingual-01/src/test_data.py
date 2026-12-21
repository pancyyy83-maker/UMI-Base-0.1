from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import clean, split_id, train_tokenizer

sample = "地球绕着太阳运动。Earth orbits the Sun. 2026!\n文字和 spaces."
assert clean("基本原理\n" + "地球围绕太阳运转，这个过程需要大约一年的时间。" * 4 + "\n参考文献\n" + "不应读入的参考文字" * 6, "zh").endswith("。")
assert split_id("abc") == split_id("abc")
tok = train_tokenizer([sample]*4)
assert tok.decode(tok.encode(sample).ids) == sample
assert tok.decode(tok.encode("未见的字🙂Ω").ids) == "未见的字🙂Ω"
assert len(set(tok.token_to_id(x) for x in ['<|user|>', '<|assistant|>', '<|end|>'])) == 3
print('data tests OK')
