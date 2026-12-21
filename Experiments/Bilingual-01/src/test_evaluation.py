from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evaluate import match_target, paired

assert match_target("收到画册的是宋乔。","宋乔","林芮")
assert not match_target("林芮给宋乔。","宋乔","林芮")
assert not match_target("Your name is Rowanna.", "Rowan")
assert match_target("Your name is Rowan!", "Rowan")
assert not match_target("It is 70426", "70426")
assert match_target("70426", "70426")
assert paired([True,False,True,True])==1
print("strict digits, both-name rejection and paired accuracy OK")
