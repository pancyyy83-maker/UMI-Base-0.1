"""Post-hoc intervention on the three already scored content readouts, with no optimizer or transfer data."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from predict import load_model
from project import ROOT, Examples, codec, read, rows, save_json, sha
from train import precision


def mention(prompt, name, tok, question=False):
    lines = prompt.splitlines(keepends=True)
    if len(lines) != 3:
        raise ValueError('Expected a printed cast, story and question')
    index = 2 if question else 1
    offset = sum(map(len,lines[:index]))
    hits = list(re.finditer(r'(?<![A-Za-z])'+re.escape(name)+r'(?![A-Za-z])', lines[index]))
    if len(hits) != 1:
        raise ValueError(f'Expected one occurrence of {name} in the designated line')
    start,stop = offset+hits[0].start(), offset+hits[0].end()
    enc = tok.encode(prompt,add_special_tokens=False)
    tokens = [i for i,(a,b) in enumerate(enc.offsets) if a<stop and b>start]
    if len(tokens)!=1 or tok.decode([enc.ids[tokens[0]]]).strip()!=name:
        raise ValueError('Oracle span is not exactly one name token')
    return tokens[0]+1


@torch.inference_mode()
def inspect_batch(model, data, indices, true_spans):
    args,_ = data.take(indices)
    ids,last,cast,body = args
    captured=[]
    hook = model.backbone.final_norm.register_forward_hook(lambda _m,_x,out:captured.append(out))
    try:
        native = model(*args,data.digits)
    finally:
        hook.remove()
    hidden = captured[0]
    row=torch.arange(len(indices))
    words=F.layer_norm(model.backbone.token(ids),(hidden.shape[-1],))
    energy=torch.bmm(model.query(hidden[row,last]).unsqueeze(1),model.key(hidden).transpose(1,2)).squeeze(1)*model.scale
    affinity=torch.bmm(model.candidate(words[row[:,None],cast]),model.value(words).transpose(1,2))*model.scale
    energy=energy.masked_fill(~body,-torch.inf)
    reconstructed=(energy[:,None,:]+affinity).logsumexp(2)-energy.logsumexp(1,keepdim=True)
    if not torch.allclose(reconstructed,native,atol=4e-5,rtol=1e-5):
        raise ValueError('Decomposition does not reproduce actual four-way logits')
    target=torch.as_tensor(true_spans)
    if not bool(body[row,target].all()):
        raise ValueError('Oracle position outside public body mask')
    # A point mass at the correct source mention leaves only the trained name affinity term.
    forced=affinity[row,:,target]
    # Independent diagnostic: aggregate the native attention only at exact matches of each printed name.
    matches=(ids[row[:,None],cast][:,:,None]==ids[:,None,:]) & body[:,None,:]
    exact=energy[:,None,:].masked_fill(~matches,-torch.inf).logsumexp(2)
    return (native.double().softmax(1),forced.argmax(1),exact.argmax(1),energy,energy.double().softmax(1))


def summarize(records):
    scores={}
    for method in ('native','forced_mention','attention_and_exact_name'):
        by_world=defaultdict(dict)
        fields={}
        for task in ('actor','patient','lookup'):
            part=[r for r in records if r['task']==task]
            fields[task]={'correct':sum(r[method]==r['gold'] for r in part),'total':len(part)}
            for r in part:
                by_world[r['case_id']][r['member'],task]=r[method]==r['gold']
        fields['pair_correct']=sum(all(v[m,t] for m in (0,1) for t in ('actor','patient')) for v in by_world.values())
        fields['pairs']=len(by_world)
        scores[method]=fields
    roles=[r for r in records if r['task']!='lookup']
    scores['attention']={'role_fields':len(roles),
        'correct_story_mention_has_higher_attention_than_other':sum(r['target_energy']>r['other_role_energy'] for r in roles),
        'correct_story_mention_is_body_attention_argmax':sum(r['attention_max']==r['span'] for r in roles),
        'mean_attention_on_correct_story_name':statistics.fmean(r['attention_on_gold'] for r in roles)}
    return scores


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    precision()
    tok=codec()
    if args.self_test:
        prompt='Cast: 2 Rosa, 0 Bea, 3 Finn, 1 Lea.\nStory: Finn helped Lea.\nNumber of Finn? 0-3 cast='
        assert mention(prompt,'Finn',tok) < mention(prompt,'Lea',tok) < mention(prompt,'Finn',tok,True)
        data=Examples([{'id':'fixture','prompt':prompt}],tok,'cpu')
        from readouts import MatchModel
        m=MatchModel(read(ROOT/'configs/round3.json'),'content').eval()
        p,forced,exact,_,_=inspect_batch(m,data,[0],[mention(prompt,'Finn',tok)])
        assert abs(p.sum().item()-1)<1e-10 and int(exact) in (1,3) and int(forced) in range(4)
        print('Verified mention disambiguation and decomposition on a hand-written example.')
        return
    start=time.perf_counter()
    decision=read(ROOT/'Experiments/event-decision.json')
    if decision['status']!='scored':
        raise ValueError('Requires already-scored familiar active events')
    public=rows(ROOT/'Data/event_inputs.jsonl')
    key={x['id']:x for x in rows(ROOT/'Data/event_key.jsonl')}
    data=Examples(public,tok,'cpu')
    spans=[]; others=[]
    for item in public:
        k=key[item['id']]
        lookup=k['task']=='lookup'
        target=k['cast'][int(k['answer'])]
        spans.append(mention(item['prompt'],target,tok,lookup))
        others.append(None if lookup else mention(item['prompt'],k['patient' if k['task']=='actor' else 'actor'],tok))
    report={'scope':'Post-hoc CPU inspection of already scored familiar-name active cases; no model updates. Forced mention uses gold annotation.',
            'event_decision_sha256':sha(ROOT/'Experiments/event-decision.json'),'source_sha256':sha(Path(__file__)),
            'oracle_cost':'One gold source-token position per question. For a role, this is the correct name in the story. For lookup, it is the name explicitly asked about.',
            'exact_name_comparator':'A separate counterfactual uses learned attention and aggregates mass only at exact occurrences of each candidate token. This is an added handwritten identity rule.',
            'device':'cpu','new_optimizer_updates':0,'new_transfer_queries':0,'by_seed':{}}
    destination=ROOT/'Experiments/mention-diagnostic'
    destination.mkdir(parents=True,exist_ok=True)
    for seed in (17,41,73):
        tag=f'content-s{seed}'
        path=ROOT/'Experiments/event'/tag/'blind.jsonl.gz'
        receipt=read(path.parent/'receipt.json')
        checkpoint=ROOT/'Models'/('event-'+tag+'.pt')
        if sha(checkpoint)!=receipt['weights_sha256'] or sha(path)!=receipt['blind_sha256']:
            raise ValueError('Mismatched blind prediction or model')
        official={r['id']:r['probs'] for r in rows(path)}
        model,_=load_model(checkpoint,'cpu')
        records=[]; max_error=0.; mismatches=0
        for start_row in range(0,len(public),48):
            ix=np.arange(start_row,min(start_row+48,len(public)))
            probs,forced,exact,e,a=inspect_batch(model,data,ix,[spans[i] for i in ix])
            for j,i in enumerate(ix):
                ident=public[i]['id']; k=key[ident]
                pred=int(probs[j].argmax())
                max_error=max(max_error,max(abs(x-y) for x,y in zip(probs[j].tolist(),official[ident])))
                mismatches+=int(pred!=int(np.argmax(official[ident])))
                records.append({'id':ident,'case_id':k['case_id'],'member':k['member'],'task':k['task'],'gold':int(k['answer']),
                    'native':pred,'forced_mention':int(forced[j]),'attention_and_exact_name':int(exact[j]),
                    'span':spans[i],'attention_max':int(e[j].argmax()),'attention_on_gold':float(a[j,spans[i]]),
                    'target_energy':float(e[j,spans[i]]),'other_role_energy':None if others[i] is None else float(e[j,others[i]])})
        if max_error>0.0003:
            raise ValueError(f'CPU scores differ materially from published GPU probabilities: {max_error}')
        detail=destination/(tag+'.jsonl.gz')
        payload=''.join(json.dumps(r,separators=(',',':'))+'\n' for r in records).encode()
        detail.write_bytes(gzip.compress(payload,mtime=0))
        report['by_seed'][str(seed)]={**summarize(records),'max_original_probability_error':max_error,
            'original_argmax_differences':mismatches,'replayed_questions':len(records),'weights_sha256':sha(checkpoint),
            'detail_sha256':sha(detail),'blind_sha256':sha(path)}
    report['elapsed_s']=time.perf_counter()-start
    save_json(ROOT/'Reports/mention-diagnostic.json',report)
    print({k:{m:v[m]['pair_correct'] for m in ('native','forced_mention','attention_and_exact_name')} for k,v in report['by_seed'].items()})


if __name__=='__main__':
    main()
