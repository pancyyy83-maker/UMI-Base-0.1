import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
from sequence import run
import time
if __name__=='__main__':
    if '--wait' in sys.argv:
        for _ in range(270):
            if (REP/'selection.json').exists(): break
            time.sleep(4)
        else: raise TimeoutError('SFT branches not finished')
    if read(REP/'selection.json')['gate']:
        assert read(REP/'task-audit.json')['incorrect_labels']==0
        run('src/binding.py')
    else: print('Numerical gate closed, no binding training')
    run('src/assess.py')
    (LOG/'finished').touch()
