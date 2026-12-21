import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
from tokenizers import Tokenizer
tok=Tokenizer.from_file(str(DATA/'tokens/tokenizer.json'))
questions_key=forbidden()
checks={}
def scan(strings,prompts,answers):
    count=0
    words=set()
    i=0
    allhits=set()
    for chunks in strings:
        i+=1
        n=norm(''.join(chunks))
        for w in questions_key:
            if w in n: allhits.add(w)
        if n in prompts: words.add(n)
        if n in answers: count+=1
    return dict(records=i,full_prompt_hits=sorted(allhits),full_context_hits=len(words),exact_answer_count=count)
def text_data():
    for d in lines(DATA/'sets/train.jsonl'):
        if len(d['turns'])==1: yield d['turns']
        else:
            for q in d['turns'][0::2]: yield [q]
    for d in lines(OLD/'Data/sft/train.jsonl'):
        for q,a in d['turns']: yield [q]
def contexts(part):
    for r in lines(DATA/'sets'/f'answer_{part}.jsonl'):
        yield norm(tok.decode(r['ids'][:r['start']]))
def main():
    full=[tok.decode(r['ids']) for r in lines(DATA/'sets/curriculum.jsonl')]
    held={norm(s) for row in lines(DATA/'sets/test.jsonl') for s in row['turns'][::2]}
    prefix=set(contexts('test'))
    train=set(contexts('train'))
    for r in lines(DATA/'sets/curriculum.jsonl'):
        train.add(norm(tok.decode(r['ids'][:r['start']])))
    for r in lines(OLD/'Data/sft/train.jsonl'):
        train.add(norm(tok.decode(r['ids'][:r['start']])))
    q=scan(text_data(),held,set())
    q.pop('exact_answer_count')
    check=scan(([s] for s in full),set(),set())
    results=dict(training_questions=q,unique_test_contexts=len(prefix),training_context_overlap=len(train & prefix),
                 new_instruction_text_hits=check['full_prompt_hits'],reserved_prompts=len(questions_key),curriculum=len(full))
    print(results)
    write(REP/'overlap.json',results)
    assert not q['full_prompt_hits'] and not check['full_prompt_hits']
if __name__=='__main__':main()
