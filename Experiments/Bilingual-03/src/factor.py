import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
seeds=[17,41,73]
def main():
    panels={}
    for name in old.cfg['panels']:
        scores=[]
        for a in seeds:
            line=[]
            for b in seeds:
                folder=LOG/f'cross-{a}-{b}'
                done=read(folder/'done.json')
                assert done['order']==read(OLD/'Logs'/f'bind-umi-{b}'/'done.json')['order']
                if a==b:
                    ref=OLD/'Logs'/f'bind-umi-{a}'/(name+'.json')
                    assert read(ref)==read(folder/(name+'.json'))
                line.append(done['metrics'][name]['both'])
            scores.append(line)
        v=np.array(scores)/192
        g=v.mean()
        head=v.mean(1)[:,None]-g
        order=v.mean(0)[None,:]-g
        interaction=v-g-head-order
        parts=[float((d**2).mean()/v.var()) for d in [head,order,interaction]]
        assert abs(sum(parts)-1)<1e-10
        panels[name]=dict(counts=scores,mean=g,init=parts[0],order=parts[1],interaction=parts[2])
    print(panels['entity'])
    write(REP/'crossover.json',dict(diagonal_match=True,panels=panels))
if __name__=='__main__':main()
