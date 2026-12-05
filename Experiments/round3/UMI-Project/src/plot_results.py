"""Plot all measured panels. A cell averages the three fixed seed-level accuracies."""
import csv
import os
from pathlib import Path
import statistics
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ARMS = ['vocab', 'digits', 'content', 'position']
ARM_LABELS = ['全词表数字生成', '四数字读出', '候选姓名内容匹配', '候选位置消融']


def panel_seeds(stage, panel):
    with (ROOT/'Reports'/f'{stage}-scores.csv').open(encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f) if r['panel'] == panel]
    numerator, denominator = ('lookup_correct','lookup_total') if stage == 'lookup' else ('pair_correct','pairs')
    values = []
    for arm in ARMS:
        cells = [100*int(r[numerator])/int(r[denominator]) for r in rows if r['arm']==arm]
        if len(cells) != 3:
            raise ValueError(f'Missing or extra seed within {stage}/{panel}/{arm}')
        values.append(cells)
    return values


def main():
    import json
    with tempfile.TemporaryDirectory(prefix='umi-mpl-') as cache:
        os.environ.setdefault('MPLCONFIGDIR',cache)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        from matplotlib.colors import LinearSegmentedColormap
        import numpy as np
        font = Path('C:/Windows/Fonts/msyh.ttc')
        if font.is_file():
            plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
        lookup = [('lookup','lookup','原题'),('lookup','permuted','仅重排'),('lookup','remapped','仅改号')]
        event = json.loads((ROOT/'Experiments/event-decision.json').read_text(encoding='utf-8'))
        transfer = json.loads((ROOT/'Experiments/transfer-decision.json').read_text(encoding='utf-8'))
        if event['status'] == 'scored':
            lookup.append(('event','active','角色互换'))
        groups = [('基础验收',lookup)]
        if transfer['status'] == 'scored':
            groups.append(('事件迁移', [('transfer', p, name) for p,name in [
                ('old_active','熟名\n主动'), ('old_passive','熟名\n被动'), ('old_focus','熟名\n宾语强调'),
                ('new_active','新名\n主动'), ('new_passive','新名\n被动'), ('new_focus','新名\n宾语强调')]]))
        fig, axes = plt.subplots(1,len(groups),figsize=(5.0*len(groups)+1.5,4.05),
                                gridspec_kw={'width_ratios':[len(g[1]) for g in groups]}, squeeze=False)
        cmap = LinearSegmentedColormap.from_list('accuracy',['#f5f5f2','#c8e3dc','#68ac9c','#176a61','#083d39'])
        for j,(name,cols) in enumerate(groups):
            ax = axes[0,j]
            from_seeds = [panel_seeds(stage,panel) for stage,panel,_ in cols]
            data = np.array([[statistics.mean(c) for c in col] for col in from_seeds]).T
            ax.imshow(data, cmap=cmap, vmin=0,vmax=100,aspect='auto')
            ax.set_title(name,loc='left',fontweight='bold',fontsize=13,pad=12)
            ax.set_xticks(range(len(cols)), [v[2] for v in cols], fontsize=10)
            ax.set_yticks(range(4), ARM_LABELS if j==0 else ['']*4,fontsize=10)
            ax.tick_params(length=0,pad=6)
            for spine in ax.spines.values():
                spine.set_visible(False)
            for row in range(4):
                for col in range(len(cols)):
                    x = data[row,col]
                    seed_detail = cols[col][0]=='event'
                    color = 'white' if x>=60 else '#182e2b'
                    ax.text(col,row-.10 if seed_detail else row, f'{x:.1f}'.removesuffix('.0'),ha='center',va='center',
                            color=color,fontweight='bold',fontsize=11)
                    if seed_detail:
                        text = ' / '.join(f'{v:g}' for v in from_seeds[col][row])
                        ax.text(col,row+.21,text,ha='center',va='center',color=color,fontsize=8)
        fig.subplots_adjust(left=.14 if len(groups)>1 else .23, right=.985, top=.78,bottom=.18,wspace=.11)
        fig.suptitle('查表与角色互换正确率（%）',x=.015,y=.98,ha='left',fontsize=16,fontweight='bold')
        fig.text(.015,.025,'查表按单题，角色按两句四项全对。大字为均值，小字为种子 17、41、73 的各自成绩。',fontsize=8.5,color='#364b47')
        fig.savefig(ROOT/'Reports/round3-results.png',dpi=170,facecolor='white')
        plt.close(fig)


if __name__ == '__main__':
    main()
