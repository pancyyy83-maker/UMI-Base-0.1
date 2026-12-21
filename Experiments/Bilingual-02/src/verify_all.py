import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
from learn import require_inputs
from binding import digest_input
from assess import variants
import torch,math
import numpy as np
def main():
    assert check_snapshot()==read(REP/'before.json')
    require_inputs('mix')
    digest_input()
    for name,arr in read(CFG/'sources.json').items():
        p=DATA/'raw'/name
        assert sha(p)==arr[-1] and p.stat().st_size==arr[-2]
    assert sha(DATA/'sets/curriculum.jsonl')==read(REP/'curriculum.json')['sha256']
    assert read(REP/'curriculum.json')['short']==sha(DATA/'short.txt')
    assert sha(REP/'before.json')==read(REP/'frozen.json')['originals']
    print('Old weights, logs and datasets OK. All eight downloads, split fingerprints, prompts and binding tasks OK.')
    select=read(REP/'selection.json')
    assert select['gate']
    assert select['sha']==sha(MOD/select['selected']/'best.pt')
    mat=read(REP/'matched.json')
    for s in ['pure','mix']:
        done=read(LOG/s/'done.json')
        assert done['trained']==mat['targets'] and done['inputs']==mat['inputs'] and done['steps']==mat['steps']
        assert read(LOG/s/'run.json')['origin']==sha(MOD/'continue/best.pt')
        assert done['replayed']==(0 if s=='pure' else mat['replace'])
    fingerprints={}
    for d in [MOD/n for n in ['continue','pure','mix','short']]+sorted(MOD.glob('bind-*')):
        stage=d.name
        info=read(LOG/stage/'done.json')
        ident=read(LOG/stage/'run.json')
        p=d/'resume.pt'
        assert sha(p)==info.get('resume',info.get('resume_sha256'))
        state=torch.load(p,map_location='cpu',weights_only=True)
        assert state.get('identity',state.get('ident'))==ident
        assert (state['step'] if 'step' in state else state['status'][3])==info['steps']
        assert state.get('opt',state.get('optimizer'))['state'] and state['cuda_rng'].numel()>0
        assert all(torch.isfinite(n).all() for n in state['model'].values() if n.is_floating_point())
        if stage.startswith('bind-'):
            assert ident['code']==sha(P/'src/binding.py') and ident['initial']==select['sha']
            for k,v in info['metrics'].items():
                rr=read(LOG/stage/(k+'.json'))
                assert len(rr['y'])==v['n']
                assert [r['label'] for r in lines(DATA/'binding'/(k+'.jsonl'))]==rr['y']
                assert sum(a==b for a,b in zip(rr['y'],rr['pred']))==v['correct']
        else:
            assert sha(d/'best.pt')==info['weights_sha256']
            if stage!='short':
                assert sha(d/'last.pt')==info['last_sha256']
                assert all(sha(P/'src'/(k+'.py'))==v for k,v in ident['code'].items())
            else:
                assert ident['code']==sha(P/'src/short.py')
            assert ident['cfg']==read(CFG/(stage+'.json'))
            w=torch.load(d/'best.pt',weights_only=True,map_location='cpu')
            assert w['step']==info['beststep'] and w['tokenizer']==sha(DATA/'tokens/tokenizer.json')
            del w
        del state
        fingerprints[stage]=sha(p)
        print(stage,'verified',info['steps'])
    assert len(fingerprints)==13
    tests=read(REP/'evaluation.json')
    tests['short']=read(REP/'short-evaluation.json')
    for k,f in {**variants(),'short':MOD/'short/best.pt'}.items():
        assert tests[k]['sha']==sha(f)
        for m in ['greedy','sample']:
            cases=tests[k][m]['cases']
            assert [q[2] for q in questions('heldout')]==[r['prompt'] for r in cases]
            assert all(len(r['history'])==len(r['prompt'].split('~')) for r in cases)
            assert all(tok.decode(r['tokens'])==r['text'] for r in cases)
        assert all(math.isfinite(r['ppl']) for r in tests[k]['metrics'].values())
    serve=read(REP/'serving.json')
    assert serve['sha']==sha(MOD/serve['selected']/'best.pt')
    assert read(REP/'task-audit.json')['checked']==read(REP/'tasks.json')['total']
    write(REP/'verified.json',dict(checkpoints=fingerprints,dialogue_lines=32,models=list(tests),serving=serve,prior_files=len(read(REP/'before.json'))))
    print('Verified 13 optimizer states, all seven evaluations, two decoding conditions, model selection and previous files.')
if __name__=='__main__':
    from scoring import tok
    torch.set_num_threads(4)
    main()
