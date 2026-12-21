import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import *
from length_probe import get_model,load,BD,BR,BM,BL,prevD,tests,compact
from train import predict
from chain import split_query
def main():
    bank,sets=load()
    basic=read(R/'verified.json')
    stats=basic['details'].copy()
    count=basic['replayed'];delta=basic['max_error']
    for a in cfg['arms']:
        for s in cfg['seeds']:
            tag=f'varied-{a}-{s}'
            m=get_model('varied',a,s)
            st=torch.load(BM/tag/'resume.pt',map_location='cpu',weights_only=True)
            record=read(BL/tag/'done.json')
            assert st['id']==read(BL/tag/'run.json') and st['curve']==read(BL/tag/'curve.json')
            assert st['digest']==read(L/f'soft-{s}'/'done.json')['order']
            assert st['step']==record['step']==768 and st['rng'].numel() and st['cuda'].numel()
            opt=torch.optim.AdamW(m.parameters(),fused=True)
            opt.load_state_dict(st['optimizer'])
            assert all(int(x['step'])==768 for x in opt.state.values()) and len(opt.state)==len(list(m.parameters()))
            for k in tests:
                for cut in [False,True] if a=='join' else [False]:
                    pred=predict(m,bank,sets[k],'marginal' if cut else None)
                    values=torch.load(BL/tag/(k+('-cut' if cut else '')+'.pt'),weights_only=True,map_location='cpu')
                    assert torch.equal(pred[0].argmax(1),values[0].argmax(1))
                    for v,t in zip(values,pred):
                        delta=max(delta,float((v-t).abs().max()))
                        assert torch.allclose(v,t,atol=1.e-6,rtol=1.e-5)
                    count+=len(pred[-1])
            stats.append(dict(name=tag,seconds=record['seconds'],inputs=record['train_input'],n=record['examples'],mib=record['peak'],start=st['curve'][0]['val']['nll'],end=st['curve'][-1]['val']['nll'],last=st['curve'][-1]['loss'],sha=record['checkpoint']))
    scores=read(BR/'results.json')['scores']
    for d,part in [(BD,'changed'),(prevD,'regular')]:
        rows=[r for k in tests for r in lines(d/(k+'.jsonl'))]
        for tag,o in scores.items():
            rec=read(BL/(tag+'.json'))[part]
            assert compact(rec,rows)[0]==o[part]
            for a,r in zip(rec,rows):
                assert a['answer'] in r['passage'] and a['first'] in r['passage']
                f,q=split_query(r['question'])
                assert f==a['first_question'] and q.replace('{}',a['first'])==a['second_question']
    assert read(BR/'manual.json')['test']==sha(C/'manual.json')
    assert read(BR/'results.json')['code']==sha(P/'src/length_probe.py')
    assert fingerprint()==read(R/'prior.json')
    assert len(stats)==36
    info=dict(n=len(stats),seconds=sum(r['seconds'] for r in stats),labels=sum(r['n'] for r in stats),train_equivalent=sum(r['inputs'] for r in stats),peak_train=max(r['mib'] for r in stats),replayed=count,max_diff=delta,
              checkpoint_bytes=sum(f.stat().st_size for f in P.rglob('resume.pt')),previous=basic['prior_files'])
    print(info)
    write(R/'archive.json',dict(**info,rows=stats))
    lines_out=['# 每次训练的资源与验证损失','','所有模型均为 768 次更新，24,576 个姓名目标。实际计算复用了冻结隐藏状态，词元数为原文与问题的 BPE 等效输入。显存为训练阶段 PyTorch 最大分配量。验证集沿用主实验，一半是整段双跳题。单跳补验模型的验证 NLL 包含它们未练习的双跳问题。','','| 实验 | 秒 | 等效输入 | MiB | 验证起点 NLL | 验证终点 NLL | 末段训练 NLL |','|---|---:|---:|---:|---:|---:|---:|']
    for x in stats:
        lines_out.append('| {name} | {seconds:.2f} | {inputs} | {mib} | {start:.4f} | {end:.4f} | {last:.5f} |'.format(**x))
    (R/'resources.md').write_text('\n'.join(lines_out)+'\n',encoding='utf8')
if __name__=='__main__':main()
