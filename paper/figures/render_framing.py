"""Render the figures in paper/research_framing.md with Python 3.9+ (standard library).

Run from any directory. Conceptual illustrations use the examples in the article.
Quantitative panels read the original CSVs at repository root.
"""
import csv
from html import escape
from math import atan2, sin, cos
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAVY, GRAY, RULE = '#192d44', '#4e6073', '#d2dce4'
BLUE, TEAL, ORANGE, VIOLET = '#2959ae', '#00796c', '#b64922', '#7745a2'
ICE, MINT, PEACH, LILAC, FOG = '#e9effc', '#e1f4ee', '#fcece2', '#f1eafa', '#f3f6f8'
WHITE = '#ffffff'
width = 1120
sans = 'Arial, Liberation Sans, sans-serif'
serif = 'Georgia, Liberation Serif, Times New Roman, serif'


def csv_rows(path):
    with (ROOT / path).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def start(height, title, desc):
    global parts
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
             f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>']
    rect(0, 0, width, height, WHITE)


def save(name):
    (HERE / (name + '.svg')).write_text('\n'.join(parts + ['</svg>', '']), encoding='utf-8')


def rect(x, y, w, h, fill=WHITE, edge='none', r=0, sw=1.5, dash=''):
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{edge}" stroke-width="{sw}" stroke-dasharray="{dash or "none"}"/>')


def line(pts, color=GRAY, sw=2, dash='', fill='none'):
    p = ' '.join(f'{x:.2f},{y:.2f}' for x,y in pts)
    parts.append(f'<polyline points="{p}" fill="{fill}" stroke="{color}" stroke-width="{sw}" stroke-dasharray="{dash or "none"}" stroke-linecap="round" stroke-linejoin="round"/>')


def arrow(pts, color=GRAY, sw=2.3, dash='', size=10):
    (u,v),(x,y)=pts[-2:]
    a=atan2(y-v,x-u)
    line(pts[:-1]+[(x-.55*size*cos(a),y-.55*size*sin(a))],color,sw,dash)
    tip=[(x-size*cos(a+b),y-size*sin(a+b)) for b in (.46,-.46)]
    line([tip[0],(x,y),tip[1],tip[0]],color,1,fill=color)


def dot(x,y,r,c,edge=WHITE,sw=1.8):
    parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}" stroke="{edge}" stroke-width="{sw}"/>')


def text(x,y,s,size=20,c=NAVY,bold=False,anchor='start',family=sans,italic=False):
    parts.append(f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{700 if bold else 400}" font-style="{"italic" if italic else "normal"}" text-anchor="{anchor}" fill="{c}">{escape(str(s))}</text>')


def center(x,y,s,size=20,c=NAVY,bold=False):
    text(x,y,s,size,c,bold,'middle')


def label(x,y,s,c=GRAY):
    text(x,y,s,16,c,True)


def panel(x,y,s):
    text(x,y,s,26,NAVY,True,family=serif)


def formula(x,y,s,c=NAVY,size=24):
    text(x,y,s,size,c,False,'middle',serif,True)
    for a in ('A', 'B'):
        parts[-1] = parts[-1].replace('r'+a, f'r<tspan dy="5" font-size="{size*.72}">{a}</tspan><tspan dy="-5">&#8203;</tspan>')


def marker(x,y,c,kind=0,r=6):
    if kind==0:
        dot(x,y,r,c)
    elif kind==1:
        rect(x-r,y-r,2*r,2*r,c,WHITE,1,1.6)
    else:
        a=[(x,y-r-1),(x+r+1,y),(x,y+r+1),(x-r-1,y)] if kind==2 else [(x,y-r-2),(x+r+1,y+r),(x-r-1,y+r)]
        line(a+[a[0]],WHITE,1.6,fill=c)


def document(x,y,ink):
    line([(x,y),(x+23,y),(x+34,y+11),(x+34,y+43),(x,y+43),(x,y)],ink,2.2,fill=WHITE)
    line([(x+23,y),(x+23,y+11),(x+34,y+11)],ink,2)
    for j,k in enumerate((26,21,24)):
        line([(x+7,y+18+8*j),(x+k,y+18+8*j)],ink,2)


def token_strip(x,y,colors,w=19,h=24):
    for i,c in enumerate(colors):
        rect(x+i*(w+4),y,w,h,c,r=3)


def policy_pair():
    start(354,'A single document under two policies','Only the city changes. Occupation and graduation year are kept. The workplace is hidden in both views.')
    panel(30,38,'One document, two disclosure policies')
    label(1088-196,36,'ILLUSTRATIVE EXAMPLE')
    rect(30,60,1060,74,FOG,r=8)
    document(49,75,NAVY)
    text(102,104,'John is a doctor. He lives in Hanoi, works at Hospital A, and graduated in 2018.',23,NAVY,False,'start',serif)
    xcols=[392,584,786,992]
    for x,s in zip(xcols,['Occupation','City','Workplace','Graduation']):
        center(x,170,s,18,GRAY,True)
    rect(487,143,194,175,'none',BLUE,9,1.8,'5 5')
    for j,(s,rule) in enumerate([('Policy A','Hide city and workplace'),('Policy B','Hide workplace only')]):
        y=186+j*68
        text(32,y+20,s,21,BLUE,True)
        text(32,y+43,rule,18,GRAY)
        for k,(x,value) in enumerate(zip(xcols,['doctor','Hanoi','Hospital A','2018'])):
            hide=(k==2 or (k==1 and j==0))
            col=ORANGE if hide else TEAL
            rect(x-87,y,174,54,PEACH if hide else MINT,r=6)
            if hide:
                line([(x-58,y+18),(x-46,y+30)],col,2.5)
                line([(x-46,y+18),(x-58,y+30)],col,2.5)
                center(x+10,y+33,'HIDE',18,col,True)
            else:
                line([(x-59,y+25),(x-54,y+30),(x-45,y+19)],col,2.7)
                center(x+11,y+33,value,21,col,True)
    center(584,341,'Only the city changes',17,BLUE,True)
    save('01_policy_pair')


def geometry():
    start(444,'Geometry of a policy pair','Schematic projected hidden states, followed by an exact two-dimensional residual example with midpoint m and half-difference d.')
    panel(29,37,'(a)  Projected hidden states')
    panel(584,37,'(b)  Common and differential components')
    text(30,67,'Same anchor, two masked references',18,GRAY)
    text(585,67,'Worked example in two dimensions',18,GRAY)
    line([(551,22),(551,415)],RULE,1.5)
    # Basis with equal scales on both axes. Left panel is a schematic.
    for x in range(68,530,52):
        line([(x,96),(x,354)],'#e8edf1',1)
    for y in range(96,356,52):
        line([(68,y),(505,y)],'#e8edf1',1)
    o=(141,308)
    for pt,col,lab,offset in [((272,126),BLUE,'Masked A',(12,-3)),((450,228),VIOLET,'Masked B',(-40,38))]:
        arrow([o,pt],col,3.6,size=15)
        dot(*pt,7,col)
        text(pt[0]+offset[0],pt[1]+offset[1],lab,20,col,True)
    dot(*o,7,NAVY)
    center(141,339,'Original',19,NAVY,True)
    formula(173,201,'rA',BLUE,25)
    formula(322,289,'rB',VIOLET,25)
    formula(275,405,'Residual = projected reference − projected source',NAVY,21)
    x0,y0,s=647,347,53
    def xy(a,b):
        return x0+a*s,y0-b*s
    for i in range(7):
        line([xy(i,0),xy(i,4.55)],RULE,1)
        center(xy(i,0)[0],371,i,16,GRAY)
    for i in range(1,5):
        line([xy(0,i),xy(6.6,i)],RULE,1)
        text(x0-16,xy(0,i)[1]+6,i,16,GRAY,False,'end')
    arrow([xy(0,0),xy(6.85,0)],GRAY,1.8)
    arrow([xy(0,0),xy(0,4.8)],GRAY,1.8)
    a,b,m=xy(2,4),xy(6,2),xy(4,3)
    for to,c in [(a,BLUE),(b,VIOLET),(m,TEAL)]:
        arrow([xy(0,0),to],c,3.4,size=15)
    arrow([m,a],ORANGE,2.8,size=13)
    arrow([m,b],ORANGE,2.8,size=13)
    for p,c in [(m,TEAL),(a,BLUE),(b,VIOLET)]:
        dot(*p,6.5,c)
    formula(745,115,'rA = (2, 4)',BLUE,22)
    formula(1012,224,'rB = (6, 2)',VIOLET,22)
    formula(854,165,'−d',ORANGE,21)
    formula(920,199,'+d',ORANGE,21)
    formula(830,252,'m',TEAL,26)
    formula(840,406,'m = (4, 3)     ·     d = (2, −1)',NAVY,23)
    save('02_residual_geometry')


def target_skill():
    data=csv_rows('reports/week25_data/metrics/e0_target_diagnostics.csv')
    data={r['arm']:r for r in data if r['target']=='shared_anchor'}
    start(372,'Predictive skill under two training targets','Week 25 shared-anchor validation. Scores and 95% bootstrap confidence intervals for three predictors.')
    panel(28,38,'Differential prediction skill')
    label(907,36,'LLAMA 3.1 8B   /   VAL 200')
    for j,(lab,c) in enumerate([('Absolute target',GRAY),('Residual target',TEAL)]):
        x=38+195*j
        marker(x,71,c,j,7)
        text(x+16,78,lab,18,c,True)
    text(1091,78,'Point estimate and 95% bootstrap CI',18,GRAY,False,'end')
    def X(v):
        return 240+(v+.17)*2030
    for k in range(-3,4):
        x=X(k/20)
        line([(x,101),(x,308)],GRAY if k==0 else RULE,1.5,'5 4' if k==0 else '')
        center(x,332,f'{k/20:.2f}',16,GRAY)
    for j,(lab,pre) in enumerate([('Ridge','policy_cond_ridge'),('MLP','policy_cond_mlp'),('Anchor Transformer','anchor_tf')]):
        y=135+j*69
        text(29,y+6,lab,19,NAVY,True)
        if j:
            line([(28,y-35),(1090,y-35)],RULE,1)
        for h,(key,c) in enumerate([('abs',GRAY),('res',TEAL)]):
            v=data[pre+'_'+key+('_beta1' if j==2 else '')]
            m,l,u=[float(v['diff_skill_'+s]) for s in ('d','lo','hi')]
            yy=y+24*h-12
            line([(X(l),yy),(X(u),yy)],c,3)
            for end in [l,u]:
                line([(X(end),yy-5),(X(end),yy+5)],c,2)
            marker(X(m),yy,c,h,7)
            text(1086,yy+6,f'{m:+.4f}',18,c,True,'end')
    center(580,360,'Differential skill  (higher is better)',18,NAVY,True)
    save('03_target_skill')


def decision_loss():
    start(356,'Decision-balanced loss','Illustrative 90 COPY, 5 EDIT and 5 KEEP tokens. Bars compare coefficients, not measured gradients.')
    panel(30,37,'How much weight does each decision receive?')
    label(889,35,'ILLUSTRATIVE EXAMPLE')
    for j,(c,lab) in enumerate([('#687e95','COPY  ·  90 tokens'),(ORANGE,'EDIT  ·  5 tokens'),(TEAL,'KEEP  ·  5 tokens')]):
        x=230+300*j
        rect(x,68,18,18,c,r=3)
        text(x+28,84,lab,19,c,True)
    for j,(s,sub,frac) in enumerate([('Uniform SFT','Per-token mean',[90,5,5]),('Balanced SFT','Group means',[25,37.5,37.5])]):
        y=117+j*96
        text(30,y+23,s,22,NAVY,True)
        text(30,y+48,sub,18,GRAY)
        x=230
        for z,c in zip(frac,['#687e95',ORANGE,TEAL]):
            w=z*8.6
            rect(x,y,w,58,c,WHITE,0,1.7)
            center(x+w/2,y+36,f'{z}%',18 if z==5 else 22,WHITE,True)
            x+=w
    line([(30,295),(1090,295)],RULE,1.5)
    text(30,331,'Group weights',19,NAVY,True)
    formula(351,332,'1  ∶  1.5  ∶  1.5',NAVY,23)
    text(1090,331,'Each EDIT or KEEP token receives 7.5× its uniform coefficient.',18,GRAY,False,'end')
    save('04_decision_balance')


def pipeline():
    start(582,'CR-JEPA and decision-balanced supervision','A trainable LoRA student predicts latent residuals and text. A frozen teacher supplies residual targets. Only the student generates at inference.')
    panel(27,39,'(a)  Training on paired policies')
    text(1091,37,'A1-J',19,TEAL,True,'end')
    # Input and student
    rect(27,74,202,167,FOG,RULE,10)
    document(48,91,NAVY)
    text(98,112,'Document',19,NAVY,True)
    text(98,134,'Shared input',16,GRAY)
    for j,(s,c,bg) in enumerate([('Policy A',BLUE,ICE),('Policy B',VIOLET,LILAC)]):
        rect(44,150+40*j,168,32,bg,c,5,1.2)
        center(128,172+40*j,s,18,c,True)
    arrow([(229,157),(269,157)])
    rect(272,74,208,167,ICE,BLUE,10)
    center(376,105,'Student LLM',22,BLUE,True)
    for y in [121,144,167]:
        rect(300,y,152,17,WHITE,BLUE,3,1.2)
        rect(420,y,32,17,BLUE,r=3)
    center(376,217,'LoRA updates',18,BLUE)
    # Output branch
    arrow([(480,114),(529,114)],BLUE)
    rect(532,74,231,93,MINT,TEAL,9)
    center(647,104,'Token predictions',19,TEAL,True)
    token_strip(566,121,['#8397ab','#8397ab',ORANGE,TEAL,'#8397ab',TEAL,'#8397ab'],20,23)
    arrow([(763,117),(811,117)],TEAL)
    rect(814,74,278,93,MINT,TEAL,9)
    center(953,106,'Balanced loss',21,TEAL,True)
    center(953,139,'COPY  /  EDIT  /  KEEP',18,TEAL)
    # Hidden branch
    arrow([(480,210),(507,210),(507,250),(529,250)],BLUE)
    rect(532,203,231,101,ICE,BLUE,9)
    center(647,232,'Anchor predictor',20,BLUE,True)
    center(647,260,'Aligned hidden states',17,GRAY)
    center(647,284,'Predicted residuals',17,BLUE)
    arrow([(763,250),(811,250)],BLUE)
    rect(814,203,278,152,LILAC,VIOLET,9)
    center(953,236,'CR-JEPA loss',21,VIOLET,True)
    formula(953,274,'L(m) + 2 L(d)',VIOLET,24)
    center(953,317,'Match both components',18,VIOLET)
    # Teacher branch
    rect(27,329,202,97,FOG,GRAY,9,1.6,'6 4')
    center(128,357,'References',19,NAVY,True)
    center(128,383,'Original + masked',17,GRAY)
    center(128,405,'views A and B',17,GRAY)
    arrow([(128,241),(128,326)],GRAY,2.1,'6 4')
    arrow([(229,378),(269,378)],GRAY,2.1,'6 4')
    rect(272,329,208,97,FOG,GRAY,9,1.6,'6 4')
    center(376,361,'Frozen teacher',20,NAVY,True)
    center(376,389,'Anchor states',18,GRAY)
    center(376,411,'No gradients',16,GRAY)
    arrow([(480,378),(529,378)],GRAY,2.1,'6 4')
    rect(532,329,231,97,FOG,GRAY,9,1.6,'6 4')
    center(647,357,'Projected residuals',19,NAVY,True)
    center(647,385,'Common target  m*',17,GRAY)
    center(647,409,'Difference target  d*',17,GRAY)
    arrow([(763,378),(786,378),(786,329),(811,329)],GRAY,2.1,'6 4')
    center(953,395,'Total loss',18,NAVY,True)
    center(953,421,'Balanced + 0.25 × CR-JEPA',18,NAVY)
    line([(27,454),(1092,454)],RULE,1.6)
    panel(27,493,'(b)  Inference')
    text(1091,490,'One model, standard decoding',18,GRAY,False,'end')
    for x,w,bg,ink,s in [(28,277,FOG,NAVY,'Document + one policy'),(413,282,ICE,BLUE,'Fine-tuned LLM'),(800,292,MINT,TEAL,'Sanitized text')]:
        rect(x,510,w,51,bg,r=6)
        center(x+w/2,542,s,20,ink,True)
    arrow([(318,535),(401,535)])
    arrow([(708,535),(788,535)])
    save('05_training_pipeline')


def layer_probe():
    data=csv_rows('results/week30/w30_e1_layer_probe.csv')
    start(470,'Layer-wise probe measurements','Qwen3.5-9B on validation. A1-J at layer 16 has differential skill 0.355 and counterfactual signal-to-noise ratio 3.019.')
    colors=[GRAY,ORANGE,TEAL,VIOLET]
    arms=['A1','A2','A1-J','A2-J']
    for i,(arm,c) in enumerate(zip(arms,colors)):
        x=36+i*128
        line([(x,31),(x+40,31)],c,3,'6 5' if i in (0,1) else '')
        marker(x+20,31,c,i,6.5)
        text(x+51,38,arm,19,c,True)
    text(1090,37,'Qwen3.5-9B   /   QuasiLeak validation',18,GRAY,False,'end')
    for j,(title,key,minval,maxval,ticks) in enumerate([
        ('(a)  Differential skill','ridge_S_d',-.02,.40,[0,.1,.2,.3,.4]),
        ('(b)  Counterfactual SNR','cf_snr',.85,3.36,[1,1.5,2,2.5,3])]):
        base=34+j*553
        panel(base,91,title)
        def X(t):
            return base+55+float(t-4)*15.8
        def Y(v):
            return 380-(v-minval)*252/(maxval-minval)
        rect(X(16)-17,122,34,258,'#e4f5ef')
        for v in ticks:
            line([(X(4)-3,Y(v)),(X(32)+3,Y(v))],RULE,1.3)
            text(base+39,Y(v)+6,f'{v:.1f}',17,GRAY,False,'end')
        for v in [4,8,12,16,24,32]:
            center(X(v),408,f'L{v}',17,TEAL if v==16 else GRAY,v==16)
        for i in (0,1,3,2):
            c=colors[i]
            rows=sorted((r for r in data if r['arm']==arms[i]),key=lambda r:int(r['layer']))
            assert len(rows)==6
            pts=[(X(int(r['layer'])),Y(float(r[key]))) for r in rows]
            line(pts,c,3.5 if i==2 else 2.5,'7 5' if i<2 else '')
            for u,v in pts:
                marker(u,v,c,i,6.8 if i==2 else 5.8)
            if i==2:
                u,v=pts[3]
                text(u+13,v-13,f"{float(rows[3][key]):.3f}",18,TEAL,True)
        center(base+277,448,'Transformer layer',18,GRAY)
    save('08_layer_probes')


def activation_patch():
    source=csv_rows('results/week30/w30_e2_frozen_patch.csv')
    data={r['tag']:float(r['strict_pct']) for r in source}
    start(408,'Activation patching at layer 16','Matched A1-J anchors raise strict compliance in A1 by 7.92 percentage points. Within-document shuffling and wrong-policy controls do not.')
    panel(28,39,'(a)  Aligned anchor patch')
    panel(470,39,'(b)  Strict compliance (%)')
    text(1091,37,'Qwen3.5-9B  /  101 pairs',17,GRAY,False,'end')
    line([(435,25),(435,382)],RULE,1.6)
    for j,(name,col,tint) in enumerate([('A1-J   /   donor',TEAL,MINT),('A1   /   host',BLUE,ICE)]):
        y=117+j*145
        text(33,y-22,name,20,col,True)
        text(390,y-22,'Layer 16',17,GRAY,False,'end')
        for z in range(9):
            hi=z in (3,4,6)
            x=35+z*40
            rect(x,y,31,43,col if hi and not j else tint,col if hi else RULE,4,2)
            if hi and j:
                rect(x+5,y+5,21,33,TEAL,r=2)
            if hi and not j:
                arrow([(x+15.5,y+46),(x+15.5,y+137)],TEAL,2.4,'5 4',10)
    center(211,350,'Replace only the selected',18,NAVY)
    center(211,374,'document-anchor activations.',18,NAVY)
    rows=[('A1 unpatched','host_A1__unpatched',GRAY),('Matched policy','A1-J_to_A1__L16__matched',TEAL),
          ('Shuffled delta','A1-J_to_A1__L16__within_doc_shuf',VIOLET),('Wrong policy','A1-J_to_A1__L16__wrong_policy',ORANGE)]
    def X(v):
        return 639+v*5.38
    for n in [0,20,40,60]:
        line([(X(n),76),(X(n),316)],RULE,1.4)
        center(X(n),341,n,16,GRAY)
    for i,(label_,key,c) in enumerate(rows):
        v=data[key]
        y=99+63*i
        text(472,y+7,label_,19,c,True)
        rect(X(0),y-13,X(v)-X(0),26,c,r=2)
        text(X(v)+11,y+6,f'{v:.2f}',18,c,True)
    line([(X(data[rows[0][1]]),78),(X(data[rows[0][1]]),312)],NAVY,1.5,'4 5')
    gain=data[rows[1][1]]-data[rows[0][1]]
    center(777,384,f'Matched patch vs. host   {gain:+.2f} percentage points',19,TEAL,True)
    save('10_anchor_patching')


def tradeoff():
    source=csv_rows('reports/week29_data/metrics/w29_factorial_main.csv')
    rows=[r for r in source if r['matched_factorial']=='True']
    start(484,'Validation trade-offs across eight objectives','Unweighted means across Llama and Qwen3.5. A1-J has the highest Strict score, A2-J the highest Joint Selection.')
    panel(30,39,'Strict compliance vs. joint selection')
    text(1090,36,'Llama 3.1 8B + Qwen3.5 9B   /   Validation',18,GRAY,False,'end')
    def X(v):
        return 108+147*(v-87)
    def Y(v):
        return 393-15.4*(v-44)
    for v in (45,50,55,60,65):
        line([(X(87),Y(v)),(X(92),Y(v))],RULE,1.3)
        text(90,Y(v)+6,v,17,GRAY,False,'end')
    for v in range(87,93):
        line([(X(v),Y(65)),(X(v),Y(44))],RULE,1.3)
        center(X(v),421,v,17,GRAY)
    center(470,460,'Joint Selection (%)',19,NAVY,True)
    parts.append('<g transform="translate(35 231) rotate(-90)">')
    center(0,0,'Strict Compliance (%)',19,NAVY,True)
    parts.append('</g>')
    offsets={'A1':(-35,-16),'A2':(-15,-16),'A1-J':(-56,-13),'A2-J':(-5,30),
             'B2':(16,8),'U-C':(15,6),'U-J':(12,-14),'U-CJ':(16,7)}
    for arm,(dx,dy) in offsets.items():
        pair=[r for r in rows if r['arm']==arm]
        assert len(pair)==2
        x=X(mean(float(r['val_js']) for r in pair))
        y=Y(mean(float(r['val_strict']) for r in pair))
        c={'A1-J':TEAL,'A2-J':VIOLET,'A1':BLUE,'A2':ORANGE}.get(arm,GRAY)
        if arm in ['A1-J','A2-J']:
            dot(x,y,15,MINT if arm=='A1-J' else LILAC,'none')
        marker(x,y,c,0 if arm.startswith('A') else 1,8)
        text(x+dx,y+dy,arm,19,c,True)
    for j,(title,arm,metric,c) in enumerate([('Highest Strict','A1-J','val_strict',TEAL),('Highest JS','A2-J','val_js',VIOLET)]):
        v=mean(float(r[metric]) for r in rows if r['arm']==arm)
        y=115+j*132
        text(885,y,title,18,GRAY,True)
        text(885,y+38,arm,25,c,True)
        text(885,y+75,f'{v:.2f}%',32,c,True,family=serif)
    for j,s in enumerate(['Uniform SFT','Balanced SFT']):
        marker(894,363+j*31,GRAY if j==0 else BLUE,1-j,7)
        text(912,369+j*31,s,17,NAVY)
    save('07_validation_tradeoff')


def displacement():
    data=csv_rows('results/week30/w30_e1_layer_probe.csv')
    rows={r['arm']:r for r in data if r['layer']=='16'}
    start(460,'Measured hidden-state displacement at layer 16','Each point is one checkpoint. Horizontal and vertical axes are reported displacement norms for unchanged and flipped decisions. Dashed rays denote equal SNR.')
    panel(27,38,'Hidden-state displacement at L16')
    text(1090,36,'Qwen3.5-9B   /   349 flip spans and 163 unchanged spans',17,GRAY,False,'end')
    def X(a):
        return 100+a*77
    def Y(a):
        return 380-13.5*a
    for k in range(0,9,2):
        line([(X(k),Y(0)),(X(k),Y(23))],RULE,1.2)
        center(X(k),405,k,17,GRAY)
    for k in range(0,21,5):
        line([(X(0),Y(k)),(X(8),Y(k))],RULE,1.2)
        text(82,Y(k)+6,k,17,GRAY,False,'end')
    for k in [1,2,3]:
        end=min(8,23/k)
        line([(X(0),Y(0)),(X(end),Y(end*k))],'#97a5b4',1.8,'6 6')
        text(X(end)-8,Y(end*k)-7,f'{k}×',16,GRAY,True,'end')
    center(405,440,'Unchanged spans  ·  mean displacement norm',18,NAVY,True)
    parts.append('<g transform="translate(33 232) rotate(-90)">')
    center(0,0,'Flip spans  ·  mean norm',18,NAVY,True)
    parts.append('</g>')
    line([(756,65),(756,428)],RULE,1.6)
    text(789,95,'Arm',18,GRAY,True)
    text(1084,95,'Flip / unchanged',18,GRAY,True,'end')
    for j,(arm,c,dx,dy) in enumerate([('A1',GRAY,17,30),('A2',ORANGE,-56,-14),
                                      ('A1-J',TEAL,-62,-5),('A2-J',VIOLET,19,6)]):
        r=rows[arm]
        u,v=float(r['unch_delta_norm_den']),float(r['flip_delta_norm_num'])
        x,y=X(u),Y(v)
        marker(x,y,c,j,8)
        text(x+dx,y+dy,arm,19,c,True)
        ly=145+j*52
        marker(798,ly-6,c,j,7)
        text(819,ly,arm,18,c,True)
        text(1085,ly,f"{v:.2f} / {u:.2f} ≈ {float(r['cf_snr']):.3f}",17,c,True,'end')
    line([(788,332),(1084,332)],RULE,1.6)
    text(789,365,'Dashed lines indicate equal SNR.',17,GRAY)
    text(789,394,'Ratios use unrounded norms.',17,GRAY)
    save('09_displacement')


def cfpo():
    start(351,'Counterfactual output supervision','For a policy B target, compare one city span under both policies with identical teacher-forced context. The paired example is illustrative.')
    panel(28,38,'CFPO on a policy-sensitive span')
    label(889,36,'ILLUSTRATIVE EXAMPLE')
    text(32,84,'Target under B',19,NAVY,True)
    rect(235,54,853,46,FOG,r=5)
    rect(590,54,67,46,LILAC,r=5)
    text(581,84,'John is a doctor, lives in',21,GRAY,False,'end')
    center(623,84,'Hanoi',21,VIOLET,True)
    text(655,84,', and graduated in 2018.',21,GRAY)
    line([(590,107),(590,115),(657,115),(657,107)],VIOLET,2.1)
    center(622,140,'Decision mask D',17,VIOLET,True)
    for j,(name,rule,ink,bg) in enumerate([('B','City allowed',VIOLET,LILAC),('A','City restricted',BLUE,ICE)]):
        y=166+j*62
        rect(29,y,241,48,bg,r=6)
        center(149,y+31,f'{name}   /   {rule}',19,ink,True)
        arrow([(272,y+24),(309,y+24)],ink)
        rect(312,y,280,48,FOG,r=5)
        center(452,y+31,'Same prefix and target',18,GRAY)
        arrow([(594,y+24),(632,y+24)],ink)
        formula(733,y+31,f'log P(“Hanoi” | {name}, …)',ink,21)
        line([(847,y+24),(867,y+24),(867,220)],GRAY,2)
    arrow([(867,220),(902,220)],GRAY)
    rect(905,166,183,110,MINT,TEAL,8)
    center(996,200,'Increase the',18,TEAL,True)
    center(996,223,'log-probability',18,TEAL,True)
    center(996,248,'gap  B − A',18,TEAL,True)
    line([(29,296),(1089,296)],RULE,1.5)
    center(560,330,'One direction shown. The paired loss also scores the target under A with the policies reversed.',18,GRAY)
    save('06_cfpo')


if __name__ == '__main__':
    policy_pair()
    geometry()
    target_skill()
    decision_loss()
    pipeline()
    layer_probe()
    activation_patch()
    tradeoff()
    displacement()
    cfpo()
