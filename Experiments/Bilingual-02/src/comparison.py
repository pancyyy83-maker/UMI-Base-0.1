import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
def per_case(v,i):
    r=v['cases'][i]
    return ('【重合】' if r['match'] else '')+('【达到上限】' if not r['end'] else '')+r['text'].replace('|','︱').replace('\n',' / ')
def main():
    result=read(REP/'evaluation.json')
    result['short']=read(REP/'short-evaluation.json')
    titles={'01-pre':'01 预训练','01-chat':'01 对话','continue':'02 续训','pure':'纯指令末步','mix':'混合末步','chosen':'混合选中步','short':'短答附加'}
    by=read(REP/'serving.json')
    deployed='short' if by['selected']=='short' else 'chosen'
    md=['# 语言测试与生成原文','','模型标签按编号区分。两个主对照分支统一取第 3000 步。网页版本为 '+titles[deployed]+'。短答是额外训练，不能并入同预算对照。','','## 独立测试困惑度','','原文章与新文本用连续 256 词元的完整窗口，丢弃文件尾不足一窗的余量，含文档分隔符。01 在本轮同一计分器下重新测量，所以与上一轮仅计文档内转移的数值略有不同。新文本中有对话和叙事。回答只计真实上下文条件下的参考回答及结束符。','','|模型|步数|原文中|原文英|新文本中|新文本英|回答中|回答英|人类中|人类英|旧问答中|旧问答英|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    keys=[t+'_'+l for t in ('article','new','qa','human','old') for l in ('zh','en')]
    for lab,r in result.items():
        row='|'.join(format(r['metrics'][k]['ppl'],'.2f') for k in keys)
        md.append(f"|{titles[lab]}|{r['step']}|{row}|")
    md+=['|目标数|—|'+'|'.join(str(result['mix']['metrics'][k]['tokens']) for k in keys)+'|','','旧 OASST 人类回答只有 15 条中文、85 条英文，作为单独小样本。新回答主要为合成文本，不能视为真实用户满意度。表示回答正常结束的指标只看是否产生终止词元。中文形式检查要求有中文字符、有结束标点、正常终止、无替换字符且四元组重复率低于 10%。多轮指标按末轮计算。','','## 32 组问题的自动指标','','|模型|解码|正常停止|四元组重复率|中文形式|规范化回答重合|严格字符串命中|','|---|---|---:|---:|---:|---:|---:|']
    for k,r in result.items():
        for t in ['greedy','sample']:
            rr=r[t]
            s=rr['summary']
            exact=[a['hit'] for a in rr['cases'] if a['mode']=='exact']
            md.append(f"|{titles[k]}|{t}|{s['end']:.1%}|{s['repeat4']:.1%}|{s['form_zh']:.1%}|{rr['exact_matches']}/32|{sum(exact)}/{len(exact)}|")
    md+=['','“重合”使用相同的全量问答答案库做保守对照，包含各分支未必实际采到的答案。只表示规范化后相同，不证明逐字背诵。严格字符串命中只有两道算术、两道复写。更多自动指标、逐条标签、原始输出和词元在 [主评测](evaluation.json) 和 [短答评测](short-evaluation.json)。','','## 相同提问的实际输出','','比较 01 对话、02 混合选中步、02 短答。多轮样例里的前文采用各自的第一轮回复。完整其余分支见[主对照实录](transcripts.md)。']
    for i,r in enumerate(result['chosen']['greedy']['cases']):
        md+=['',f"### {i+1}. "+r['prompt'].replace('~',' → '),'','~~~text']
        for lab in ['01-chat','chosen','short']:
            for t in ['greedy','sample']:
                a=result[lab][t]['cases'][i]
                md+=[titles[lab]+' / '+t+(' / 重合' if a['match'] else '')+(' / 到上限' if not a['end'] else '')]
                md.extend(u+'\n'+v for u,v in a['history'])
        md+=['~~~']
    (REP/'comparison.md').write_text('\n'.join(md),encoding='utf8')
if __name__=='__main__':main()
