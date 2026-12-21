"""Transparent, synthetic practice. These examples are never used as a hidden test set."""
import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZH_NAMES = '小林 小南 小川 小雨 小松 小刚 小乔 小星 小雅 小安 小云 小陈 小梅 小白 小明 小红 小王 小米 小李 小飞 小文 小山 小河 小蓝 大海 阿东 阿宁 阿强 林风 李青 张平 陈晓 马可 张伟 王芳 小花 宁宁 乐乐 佳佳 安安 晨晨 天天 月月 青青 雨桐 远山 林月 白雪 明月 小方 小杰 可可 小鱼 小冰'.split()
EN_NAMES = 'Alice Ben Tom Jack Lily Rose Mike Bob Mary John Anna David Jane Peter Ann Sophie Paul Lucy Grace Mia Max Amy Zoe Jim Sam Leo Daniel Kate Bella Oliver Hugo James Ruby Nora Hank Steve Jill Molly Ray Anne Luke Fiona Tina April Eva Julia Kay Helen Liam Emily Sara Alex Clara Oliver Henry Charlie Joe Tony Andy Ella Noah Jack Rachel Lisa Emma Frank'.split()
NOUNS = [
    ('苹果','apple'),('香蕉','banana'),('橙子','orange'),('书','book'),('猫','cat'),('狗','dog'),
    ('花','flower'),('铅笔','pencil'),('椅子','chair'),('帽子','hat'),('手表','watch'),('钥匙','key'),
    ('杯子','cup'),('石头','stone'),('球','ball'),('玩具','toy'),('信','letter'),('照片','photo'),
    ('树叶','leaf'),('电脑','computer'),('笔记本','notebook'),('手机','phone'),('盒子','box'),
    ('自行车','bike'),('吉他','guitar'),('书包','bag'),('桌子','table'),('礼物','gift'),('纸','paper'),
    ('星星','star'),('月亮','moon'),('太阳','sun'),('水','water'),('牛奶','milk'),('面包','bread'),
    ('音乐','music'),('朋友','friend'),('家','home'),('早上好','good morning'),('谢谢','thank you'),
    ('你好','hello'),('世界','world'),('学习','study'),('城市','city'),('小鸟','bird'),('鱼','fish'),
    ('早晨','morning'),('红色','red'),('蓝色','blue'),('绿色','green'),('再见','goodbye'),('晚安','good night')]
COLORS = [('蓝色','blue'),('红色','red'),('白色','white'),('黑色','black'),('绿色','green'),('粉色','pink'),
          ('棕色','brown'),('紫色','purple'),('黄色','yellow'),('橙色','orange'),('灰色','gray')]
PLACES = [('厨房','kitchen'),('客厅','living room'),('卧室','bedroom'),('公园','park'),('花园','garden'),
          ('教室','classroom'),('图书馆','library'),('书房','study'),('学校','school'),('办公室','office'),
          ('院子','yard'),('车库','garage'),('车站','station'),('商店','shop')]
CAPITALS = [('中国','北京','China','Beijing'),('英国','伦敦','the United Kingdom','London'),
            ('法国','巴黎','France','Paris'),('日本','东京','Japan','Tokyo'),('德国','柏林','Germany','Berlin'),
            ('意大利','罗马','Italy','Rome'),('加拿大','渥太华','Canada','Ottawa'),('美国','华盛顿','the United States','Washington, D.C.'),
            ('澳大利亚','堪培拉','Australia','Canberra'),('西班牙','马德里','Spain','Madrid'),('俄罗斯','莫斯科','Russia','Moscow'),
            ('埃及','开罗','Egypt','Cairo'),('韩国','首尔','South Korea','Seoul'),('印度','新德里','India','New Delhi')]


def anchors():
    with (ROOT/'Data/lessons.tsv').open(encoding='utf8') as f:
        for zq,za,eq,ea in csv.reader(f,delimiter='\t'):
            for questions,answer,lang in ((zq,za,'zh'),(eq,ea,'en')):
                for q in questions.split('|'):
                    yield lang, [(q,answer)]
    for zh,en in NOUNS:
        for p in [f'{zh}用英语怎么说？',f'把“{zh}”翻译成英文。',f'翻译成英文：{zh}',f'Translate into English: {zh}']:
            yield 'en',[(p,en)]
        for p in [f'{en}是什么意思？',f'翻译成中文：{en}',f'Translate into Chinese: {en}',f'How do you say {en} in Chinese?']:
            yield 'zh',[(p,zh)]
    for country,city,nation,capital in CAPITALS:
        for q in [f'{country}的首都是哪里？',f'{country}首都在哪？',f'{country}的首都是什么？']:
            yield 'zh',[(q,f'{country}的首都是{city}。')]
        for q in [f'What is the capital of {nation}?',f'What is the capital city of {nation}?']:
            yield 'en',[(q,f'The capital of {nation} is {capital}.')]


def practice(seed=7721):
    rng = random.Random(seed)
    pick = rng.choice
    for lang,names,n in [('zh', ZH_NAMES,0),('en',EN_NAMES,1)]:
        zh = lang=='zh'
        for name in sorted(set(names)):
            if zh:
                greetings = (f'你好，我叫{name}。',f'我叫{name}',f'我的名字是{name}。',f'我是{name}。',f'嗨，我叫{name}，你呢？')
                replies = (f'你好，{name}！很高兴认识你。',f'很高兴认识你，{name}！我是 UMI。')
                questions = ('我叫什么名字？','我叫什么？','我的名字是什么？','你记得我叫什么吗？','还记得我的名字吗？')
            else:
                greetings = (f'My name is {name}.',f"Hi, I'm {name}.",f'I am {name}.',f'Hello, my name is {name}.')
                replies = (f'Nice to meet you, {name}!',f"Hi, {name}! I'm UMI.")
                questions = ("What's my name?",'What is my name?','Do you remember my name?','Who am I?')
            for greeting in greetings:
                reply = pick(replies)
                yield lang,[(greeting,reply)]
                for question in rng.sample(questions,2):
                    answer = f'你叫{name}。' if zh else f'Your name is {name}.'
                    yield lang,[(greeting,reply),(question,answer)]
        for i in range(1200):
            a,b = rng.sample(sorted(set(names)),2)
            thing = pick(NOUNS[:28])[n]
            receiver = rng.random()<0.5
            if zh:
                fact = pick([f'{a}把{thing}送给了{b}。',f'{a}给了{b}一个{thing}。',f'{a}把{thing}交给了{b}。'])
                q = pick([f'谁收到了{thing}？',f'谁拿到了{thing}？','收东西的是谁？']) if receiver else pick([f'谁送出了{thing}？','是谁送的？'])
                yield lang,[(fact+q, (b if receiver else a)+'。')]
            else:
                fact = pick([f'{a} gave the {thing} to {b}.',f'{a} handed the {thing} to {b}.',f'{a} gave {b} the {thing}.'])
                q = pick([f'Who received the {thing}?','Who got it?']) if receiver else pick([f'Who gave the {thing}?','Who gave it away?'])
                yield lang,[(fact+' '+q, (b if receiver else a)+'.')]
        for i in range(1100):
            noun = pick(NOUNS[:28])[n]
            c1,c2 = [v[n] for v in rng.sample(COLORS,2)]
            p1,p2 = [v[n] for v in rng.sample(PLACES,2)]
            target = rng.randrange(2)
            c,p = [(c1,p1),(c2,p2)][target]
            if zh:
                fact = f'{c1}的{noun}在{p1}，{c2}的{noun}在{p2}。'
                q = pick([f'{c}的{noun}在哪里？',f'{c}的{noun}在哪儿？'])
                yield lang,[(fact+q,f'在{p}。')]
            else:
                fact = f'The {c1} {noun} is in the {p1}. The {c2} {noun} is in the {p2}.'
                yield lang,[(fact+f' Where is the {c} {noun}?',f'In the {p}.')]
        for i in range(1000):
            a,b = rng.sample(sorted(set(names)),2)
            color = pick(COLORS)[n]
            obj = pick(NOUNS[:25])[n]
            if zh:
                first = pick([f'{a}喜欢{color}。',f'{a}最喜欢的颜色是{color}。'])
                yield lang,[(first+f'{a}喜欢什么颜色？',color+'。')]
                topic = pick(['暗号','代号','口令'])
                yield lang,[(f'我们的{topic}是{obj}。','好的，我记住了。'),(f'我们的{topic}是什么？',obj+'。')]
            else:
                yield lang,[(f"{a}'s favorite color is {color}. What color does {a} like?",color.capitalize()+'.')]
                topic = pick(['secret word','code word','password for this game'])
                yield lang,[(f'Our {topic} is {obj}.','Got it.'),(f'What is our {topic}?',obj.capitalize()+'.')]
        for i in range(1300):
            digits = ''.join(rng.choices('0123456789',k=rng.randint(2,6)))
            if zh:
                question = pick(['请照抄：','重复这串数字：','只写出下面的数字：','复述数字：'])
            else:
                question = pick(['Copy these digits: ','Repeat this number: ','Write these digits in order: ','Repeat: '])
            yield lang,[(question+digits,digits)]
        for a in range(11):
            for b in range(11):
                for value,q in [(a+b, f'{a}+{b}'), (a*b,f'{a}×{b}'),(max(a,b)-min(a,b),f'{max(a,b)}-{min(a,b)}')]:
                    yield lang,[((q+'等于多少？') if zh else f'What is {q}?',str(value))]
                    yield lang,[((q+'=?') if zh else f'Calculate {q}.',str(value))]
