"""Run the frozen prompts and untouched tests once model selection is complete."""
from pathlib import Path
from collections import Counter
import json
import mmap
import re
import sys
import time
import unicodedata
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from streams import ROOT,read_json,write_json,sha256
from inference import LocalModel,Conversation
from train import heldout
from sft_data import evaluate_sft,read_split

REPORT = ROOT/'Reports'


def contains(text,term):
    if term.isascii():
        return re.search(r'\b'+re.escape(term)+r'\b',text,re.I) is not None
    return term in text


def match_target(text,target,distractor=None):
    if target.isdigit():
        return text.strip()==target
    return contains(text,target) and (distractor is None or not contains(text,distractor))


def paired(values):
    if len(values)%2:
        raise ValueError('Counterfactual member missing')
    return sum(a and b for a,b in zip(values[::2],values[1::2]))


def norm(text):
    return re.sub(r'[\W_]+','',unicodedata.normalize('NFKC',text).casefold())


def annotate(rows):
    questions = set()
    answers = set()
    for item in read_split('train'):
        for question,reply in item['turns']:
            questions.add(norm(question))
            answers.add(norm(reply))
    turns = [turn for row in rows for turn in row['turns']]
    for turn in turns:
        turn['seen_sft_question'] = norm(turn['q']) in questions
        turn['seen_sft_answer'] = bool(norm(turn['text'])) and norm(turn['text']) in answers
        turn['literal_question_in_wiki'] = False
        turn['literal_answer_in_wiki'] = False
    for lang in ('en','zh'):
        path = ROOT/'Data/documents'/f'{lang}_train.jsonl'
        with path.open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as content:
            for turn in turns:
                for field,key in [('q','literal_question_in_wiki'),('text','literal_answer_in_wiki')]:
                    text = turn[field]
                    if text and not turn[key]:
                        needle = json.dumps(text,ensure_ascii=False)[1:-1].encode()
                        turn[key] = content.find(needle)>=0


def dialogues(engine):
    prompts = ROOT/'configs/dialogue_eval.json'
    reference = read_json(ROOT/'Data/sft/manifest.json')['inputs']['configs/dialogue_eval.json']
    assert sha256(prompts)==reference
    examples = read_json(prompts)
    chat = Conversation(engine)
    results=[]
    for idx,(group,lang,prompt,target) in enumerate(examples):
        history=[]
        trace=[]
        for q in prompt if isinstance(prompt,list) else [prompt]:
            generated=chat.reply(q,history,72,0,218)
            trace.append(dict(q=q,**generated))
            history.append((q,generated['text']))
        distractor=examples[idx^1][3] if 14<=idx<22 else None
        passed = match_target(trace[-1]['text'],target,distractor) if target is not None else None
        results.append(dict(id=idx+1,group=group,lang=lang,turns=trace,
                            expected=target,wrong_alternative=distractor,hit=passed))
    annotate(results)
    groups={'copy':(12,14),'contrast':(14,22),'recall':(22,26)}
    metrics={}
    for label,(i,j) in groups.items():
        flags = [r['hit'] for r in results[i:j]]
        metrics[label]=dict(hit=sum(flags),total=len(flags))
        if label=='contrast':
            metrics[label].update(both=paired(flags),pairs=len(flags)//2)
    metrics['turns']=sum(len(r['turns']) for r in results)
    metrics['exact_sft_answer_turns']=sum(t['seen_sft_answer'] for r in results for t in r['turns'])
    metrics['exact_sft_question_turns']=sum(t['seen_sft_question'] for r in results for t in r['turns'])
    metrics['empty_turns']=sum(not t['text'].strip() for r in results for t in r['turns'])
    metrics['not_ended_turns']=sum(not t['stopped_on_end'] for r in results for t in r['turns'])
    write_json(REPORT/'dialogue.json',dict(weights_step=engine.step,temperature=0,limit=72,
               prompt_sha256=reference,metrics=metrics,examples=results))
    print('Conversation metrics', metrics, flush=True)
    return metrics


def full_evaluation():
    then=time.perf_counter()
    report={}
    for phase in ('pretrain','sft'):
        engine=LocalModel(ROOT/'Models'/phase/'best.pt','cuda')
        cfg=read_json(ROOT/'configs'/f'{phase}.json')
        result=dict(step=engine.step,parameters=engine.parameters,device=engine.device_name,
                    weights_sha256=sha256(ROOT/'Models'/phase/'best.pt'))
        for part in ('val','test'):
            result['article_'+part] = heldout(engine.model,cfg,part=part,limit=None)
            result['assistant_'+part] = evaluate_sft(engine.model,cfg,part=part,detail=True)
            print(phase,part,result['article_'+part],flush=True)
        prompts=['今天早上，天空中','地球围绕太阳','The sky over the river','A small bird flew']
        samples=[]
        for i,prompt in enumerate(prompts):
            ids=engine.text_input(prompt)
            samples.append(dict(prompt=prompt,top_five=engine.top(ids),
                                continuation=engine.generate(ids,48,0.75,112+i),seed=112+i,temperature=0.75))
        result['raw_language_samples']=samples
        if phase=='sft':
            result['dialogue'] = dialogues(engine)
        report[phase]=result
        write_json(REPORT/'evaluation.json',report)
        del engine
        torch.cuda.empty_cache()
    report['elapsed_s']=time.perf_counter()-then
    write_json(REPORT/'evaluation.json',report)


if __name__=='__main__':
    full_evaluation()
