"""Reproducible scientific diagrams and plots for the GRN Markdown talk."""
from pathlib import Path
import json
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

OUT=Path(__file__).resolve().parent
# Preserve the authors' original SVG artwork and render it for Markdown viewers.
for original in ('paper_fig2_hbq','paper_fig4_framework'):
    svg=OUT/(original+'.svg')
    if svg.exists():
        import pymupdf
        with pymupdf.open(svg) as doc:
            doc[0].get_pixmap(matrix=pymupdf.Matrix(4,4),alpha=False).save(svg.with_suffix('.png'))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':19,'text.color':'#152a42',
                     'axes.labelcolor':'#152a42','axes.spines.top':False,'axes.spines.right':False})
BLUE='#2874b2'; ORANGE='#d57522'; GREEN='#24816c'; GREY='#eaf0f5'; INK='#152a42'
def canvas():
    f,a=plt.subplots(figsize=(16,6.7)); f.subplots_adjust(left=.035,right=.97,top=.96,bottom=.07)
    a.set(xlim=(0,16),ylim=(0,7)); a.axis('off'); return f,a
def box(a,x,y,w,h,text,c=GREY,size=20):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.12,rounding_size=0.10',fc=c,ec='none'))
    a.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size,color='white' if c in (BLUE,ORANGE,GREEN,INK) else INK)
def arrow(a,x,y,xx,yy,label=None):
    a.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle='-|>',mutation_scale=22,lw=2,color=INK))
    if label:a.text((x+xx)/2,(y+yy)/2+.22,label,ha='center',fontsize=16)
def save(f,name):
    f.savefig(OUT/(name+'.png'),dpi=120,facecolor='white'); plt.close(f)

f,a=canvas()
a.text(.5,5.5,'Continuous latents',fontsize=35,color=BLUE); a.text(.5,2.1,'Discrete visual codes',fontsize=35,color=ORANGE)
a.text(9.1,5.5,'DIFFUSION / FLOW',fontsize=25,color=BLUE); a.text(9.1,2.1,'GRN',fontsize=30,color=ORANGE)
a.plot([.5,15.3],[3.8,3.8],color=GREY,lw=3)
for i,v in enumerate(['−0.31','+0.72','−1.08','+0.46']):box(a,.6+i*2,4.2,1.65,.7,v,size=21)
for i,v in enumerate(['0011','1010','0110','1101']):box(a,.6+i*2,.8,1.65,.7,v,c=ORANGE,size=21)
save(f,'01_cover')

f,a=plt.subplots(figsize=(16,3.5));f.subplots_adjust(left=.025,right=.98,bottom=.07,top=.96)
a.set(xlim=(0,16),ylim=(0,3.5));a.axis('off')
for y,problem,proposal,col in [
    (2.55,'Discrete tokenizer loses detail','HBQ: finer latent precision',ORANGE),
    (1.45,'Committed tokens preserve mistakes','Global refinement: revise earlier labels',BLUE),
    (.35,'Fixed steps ignore sample difficulty','Entropy-guided round budget',GREEN)]:
    box(a,.2,y,6.6,.65,problem,size=19)
    box(a,8.1,y,7.6,.65,proposal,col,size=19)
    arrow(a,6.95,y+.325,7.95,y+.325)
save(f,'01b_background')

f,a=canvas()
for y,label,color in [(4.6,'Diffusion / flow',BLUE),(1.5,'GRN',ORANGE)]:
    a.text(.2,y+1.2,label,fontsize=24,color=color)
    box(a,.3,y,3.5,.85,'Text encoder',color); box(a,5.1,y,5.4,.85,'Repeated whole-grid updates',color); box(a,11.8,y,3.7,.85,'Visual decoder',color)
    arrow(a,3.9,y+.43,5,y+.43);arrow(a,10.6,y+.43,11.7,y+.43)
a.text(8,3.6,'The main difference is inside the repeated update',ha='center',fontsize=25)
save(f,'02_pipeline')

for name,kind,color,left,pred,update in [
 ('03_diffusion','Diffusion / flow',BLUE,'Gaussian\nlatent noise','Noise / velocity /\nclean-latent prediction','Scheduler\nupdates latent'),
 ('04_grn','GRN',ORANGE,'Random\nHBQ labels','Categorical logits\nfor all visual labels','Sample labels\nand mix with noise')]:
    f,a=canvas();box(a,.3,4.5,3,.95,left,color);box(a,5,4.5,5.5,.95,'Current whole-grid state',color)
    arrow(a,3.5,5,4.8,5);box(a,5,2.25,5.5,1.1,pred);arrow(a,7.75,4.4,7.75,3.5)
    box(a,11.7,2.25,3.8,1.1,update,color);arrow(a,10.7,2.8,11.5,2.8)
    arrow(a,13.6,3.5,13.6,5);arrow(a,13.6,5,10.7,5)
    box(a,.3,.45,3.7,1,'Visual decoder' if kind!='GRN' else 'Reconstruct + decode',size=19)
    arrow(a,13.6,2.1,13.6,1)
    arrow(a,13.6,1,4.2,1,'finish: final latent' if kind!='GRN' else 'finish: predicted labels')
    a.text(8,6.5,'Every round can revise the whole representation',ha='center',fontsize=23)
    save(f,name)

f,a=canvas();box(a,6.3,5.7,3.4,.7,'Bounded scalar',ORANGE)
for x,txt in [(4,'0: negative'),(12,'1: positive')]:box(a,x-1.8,3.9,3.6,.8,txt);arrow(a,8,5.6,x,4.8)
for x,txt,p in [(1.9,'00\n−0.75',4),(6,'01\n−0.25',4),(10,'10\n+0.25',12),(14.1,'11\n+0.75',12)]:
    box(a,x-1.5,1.4,3,1.3,txt,ORANGE);arrow(a,p,3.8,x,2.8)
a.text(8,.35,'Two-bit illustration: four uniform bin centers',ha='center',fontsize=22)
save(f,'05_hbq')

f,a=canvas()
box(a,.5,4.8,5.8,1,'One 16-way classifier',BLUE);box(a,9.2,4.8,6,1,'Four binary classifiers',ORANGE)
box(a,.5,2.6,5.8,1.15,'Bin index 0…15\n16 logits per channel')
for i in range(4):box(a,9.3+i*1.55,2.6,1.25,1.15,f'b{i+1}\n0 / 1',ORANGE,size=18)
arrow(a,3.4,4.7,3.4,3.9);arrow(a,12.2,4.7,12.2,3.9)
a.text(8,1.15,'Same quantized information, different output factorization',ha='center',fontsize=24)
a.text(8,.35,'All four bits are predicted in the same transformer round',ha='center',fontsize=21)
save(f,'06_heads')

f,axs=plt.subplots(1,2,figsize=(16,6.7));f.subplots_adjust(left=.08,right=.96,bottom=.19,top=.83,wspace=.3)
for ax,power,title in [(axs[0],1,'Round count K'),(axs[1],2,'Visual token count N')]:
    x=np.array([1,2,4]);y=x**power
    ax.plot(x,y,'o-',lw=4,color=ORANGE,ms=10);ax.set(xticks=x,yticks=y,xlabel=f'{title} multiplier',ylabel='Relative work',title='Backbone work' if power==1 else 'Full-attention term')
    ax.grid(alpha=.2)
    for xx,yy in zip(x,y):ax.annotate(f'{yy}×',(xx,yy),xytext=(0,12),textcoords='offset points',ha='center')
    ax.set_ylim(0,max(y)*1.22)
f.text(.5,.96,'Dense GRN and DiT backbones share the same scaling form',ha='center',fontsize=24)
save(f,'07_complexity')

f,a=canvas();box(a,.3,4.6,3,.9,'Warm-up rounds',ORANGE);box(a,4.5,4.6,3.7,.9,'Prediction entropy');arrow(a,3.5,5.05,4.3,5.05)
for x,k,color in [(3,20,GREEN),(8,35,BLUE),(13,50,ORANGE)]:
    box(a,x-1.9,1.8,3.8,1.05,f'{k} rounds',color);arrow(a,6.4,4.45,x,3.05)
    a.text(x,1.15,{20:'Lower uncertainty',35:'Intermediate',50:'Higher uncertainty'}[k],ha='center',fontsize=19)
a.text(8,.25,'Illustrative budgets: 105 sample-rounds instead of 150',ha='center',fontsize=23)
save(f,'08_adaptive')

f,a=canvas()
for x,title,col in [(.4,'GRN: proposed adaptive rounds',ORANGE),(8.5,'Diffusion: vLLM-Omni TeaCache',BLUE)]:
    box(a,x,5.65,7.1,.8,title,col,size=22)
box(a,.4,3.85,7.1,1.1,'Warm-up → average label entropy',size=22)
box(a,.4,1.85,7.1,1.1,'Lower uncertainty → fewer rounds',ORANGE,size=22)
arrow(a,3.95,3.7,3.95,3.1)
box(a,8.5,3.85,7.1,1.1,'Estimate change between timesteps',size=22)
box(a,8.5,1.85,7.1,1.1,'Small change → reuse cached residual',BLUE,size=21)
arrow(a,12.05,3.7,12.05,3.1)
a.text(3.95,1.15,'Must actually stop completed requests',ha='center',fontsize=18)
a.text(12.05,1.15,'Keep schedule; skip expensive recomputation',ha='center',fontsize=18)
a.text(8,.3,'Both can adapt work; neither guarantees preserved output quality',ha='center',fontsize=23)
save(f,'08b_adaptive_comparison')

data=[('SD3 Medium',2.37,.62),('SDXL',2.84,.55),('FasterGRN',3.23,.71),('GRN',6.55,.72),('FLUX.1-dev',9.30,.67)]
f,a=plt.subplots(figsize=(16,6.7));f.subplots_adjust(left=.22,right=.92,top=.89,bottom=.17)
colors=[BLUE,BLUE,GREEN,ORANGE,BLUE]
a.barh([d[0] for d in data],[d[1] for d in data],color=colors,height=.58);a.invert_yaxis();a.set(xlim=(0,10.5),xlabel='Reported sampling latency (seconds / image, lower is better)')
for i,d in enumerate(data):a.text(d[1]+.12,i,f'{d[1]:.2f} s',va='center',fontsize=22)
a.text(.0,1.06,'One H100 study, 1024 × 1024, model-specific settings',transform=a.transAxes,fontsize=23)
save(f,'09_latency')

f,a=plt.subplots(figsize=(16,6.7));f.subplots_adjust(left=.11,right=.95,top=.89,bottom=.19)
for n,t,g in data:
    col=ORANGE if n=='GRN' else GREEN if n=='FasterGRN' else BLUE
    a.scatter(t,g,s=250,color=col,zorder=3)
    offset={'SD3 Medium':(15,12),'SDXL':(15,12),'FasterGRN':(-22,20),'GRN':(12,14),'FLUX.1-dev':(-140,-30)}[n]
    a.annotate(n,(t,g),xytext=offset,textcoords='offset points',fontsize=20)
a.set(xlim=(0,10.5),ylim=(.50,.80),xlabel='Reported sampling latency (seconds / image, lower is better)',ylabel='GenEval (higher is better)')
a.grid(alpha=.2);a.text(.02,.97,'Better adherence',transform=a.transAxes,va='top',fontsize=19)
a.text(.02,.05,'Lower latency',transform=a.transAxes,fontsize=19)
save(f,'09b_tradeoff')



f,axs=plt.subplots(1,3,figsize=(16,6.7));f.subplots_adjust(left=.07,right=.98,bottom=.22,top=.83,wspace=.42)
for ax,title,vals,limits,fmt in [(axs[0],'GenEval ↑',[.72,.71],(0,1),'.2f'),(axs[1],'DPG-Bench ↑',[85.64,84.73],(0,100),'.2f'),(axs[2],'COCO2017 FID ↓',[33.59,32.16],(0,40),'.2f')]:
    ax.bar([0,1],vals,color=[ORANGE,GREEN],width=.6);ax.set(xticks=[0,1],xticklabels=['GRN','FasterGRN'],ylim=limits,title=title)
    ax.tick_params(axis='x',labelsize=17)
    for i,v in enumerate(vals):ax.text(i,v+limits[1]*.025,format(v,fmt),ha='center',fontsize=20)
f.text(.5,.95,'Acceleration preserves some metrics and slightly reduces others',ha='center',fontsize=23)
save(f,'10_quality')

f,a=plt.subplots(figsize=(16,6.7));f.subplots_adjust(left=.24,right=.94,top=.88,bottom=.17)
q=sorted(data,key=lambda row:row[2],reverse=True)
a.barh([d[0] for d in q],[d[2] for d in q],color=[ORANGE if d[0]=='GRN' else GREEN if d[0]=='FasterGRN' else BLUE for d in q],height=.58)
a.invert_yaxis();a.set(xlim=(0,1),xlabel='GenEval overall (higher is better)')
for i,d in enumerate(q):a.text(d[2]+.015,i,f'{d[2]:.2f}',va='center',fontsize=23)
a.text(0,1.07,'Same study as the latency chart: compositional adherence',transform=a.transAxes,fontsize=23)
save(f,'10_geneval')

adherence=[('GRN 2B',.72,85.64),('FLUX.1-dev',.67,84.00),('SD3 Medium',.62,84.10),('SDXL',.55,74.70)]
f,axs=plt.subplots(1,2,figsize=(16,6.7),sharey=True)
f.subplots_adjust(left=.18,right=.96,top=.85,bottom=.17,wspace=.22)
for ax,col,title,limit,fmt in [(axs[0],1,'GenEval (higher is better)',1,'.2f'),(axs[1],2,'DPG-Bench (higher is better)',100,'.2f')]:
    vals=[row[col] for row in adherence]
    ax.barh(range(4),vals,color=[ORANGE,BLUE,BLUE,BLUE],height=.55)
    ax.set(xlim=(0,limit),title=title,yticks=range(4),yticklabels=[row[0] for row in adherence])
    for i,v in enumerate(vals):ax.text(v+limit*.015,i,format(v,fmt),va='center',fontsize=21)
axs[0].invert_yaxis()
f.text(.5,.96,'Reported prompt adherence in the same study',ha='center',va='top',fontsize=25)
save(f,'10_adherence')

f,a=canvas();box(a,.3,4.8,4.5,.9,'Generated image');
for x,label,sub in [(2.6,'Prompt adherence','Objects, counts, relations'),(8,'Perceptual quality','Detail, artifacts, aesthetics'),(13.4,'Distribution quality','FID, diversity, coverage')]:
    box(a,x-2.35,2.15,4.7,1.15,label,BLUE,size=21);a.text(x,1.45,sub,ha='center',fontsize=17)
    arrow(a,4.9,5.2,x,3.5)
a.text(8,.35,'Tokenizer reconstruction and generated-image quality are different tests',ha='center',fontsize=23)
save(f,'11_quality_axes')

f,a=canvas();box(a,.3,4.3,3.3,1.2,'UMT5\ntext encoder',BLUE);box(a,5,4.3,5.2,1.2,'GRN\nrefinement worker',ORANGE);box(a,11.6,4.3,3.9,1.2,'HBQ\nvisual decoder',GREEN)
arrow(a,3.8,4.9,4.8,4.9);arrow(a,10.4,4.9,11.4,4.9)
a.plot([.3,15.5],[3.45,3.45],lw=3,color=GREY)
a.text(.4,2.45,'Full',fontsize=22);a.text(4,2.45,'1 worker: encode + refine + decode',fontsize=22)
a.text(.4,1.55,'EG',fontsize=22);a.text(4,1.55,'2 workers: encode / refine + decode',fontsize=22)
a.text(.4,.65,'EGD',fontsize=22);a.text(4,.65,'3 workers: encode / refine / decode',fontsize=22)
save(f,'12_omni')

f,a=canvas();events=[('Apr 14','GRN release',BLUE),('Jun 26','Unified 8B\nannouncement',BLUE),('Sep 17','RefineEdit',GREEN),('Nov 15','FastGRN',ORANGE),('Nov 25','FasterGRN',ORANGE)]
a.plot([.7,15.1],[3.45,3.45],color=INK,lw=2)
for x,(date,label,col) in zip(np.linspace(1.1,14.8,5),events):
    a.scatter(x,3.45,s=180,c=col);a.text(x,4.05,date,ha='center',fontsize=23);a.text(x,2.35,label,ha='center',va='center',fontsize=21,color=col)
a.text(8,5.8,'Selected 2026 milestones, checked December 16',ha='center',fontsize=25)
a.text(8,.8,'Official release history and independent research are separate tracks',ha='center',fontsize=22)
save(f,'13_timeline')

f,a=canvas()
for x,title,col in [(0.5,'FastGRN',BLUE),(8.5,'FasterGRN',ORANGE)]:box(a,x,5.2,7,.9,title,col,size=26)
box(a,.5,2.8,7,1.4,'Train a few-step student\nChange the weights',BLUE)
box(a,8.5,2.8,7,1.4,'Change inference on a frozen model\nAdvance schedule, reuse stable tokens',ORANGE,size=21)
arrow(a,4,5.05,4,4.4);arrow(a,12,5.05,12,4.4)
a.text(4,1.5,'4-step T2I student\n256² evaluation setting',ha='center',fontsize=22)
a.text(12,1.5,'2.03× reported sampling speedup\n1024², one H100',ha='center',fontsize=22)
save(f,'14_followups')

f,a=canvas()
for y,head,body,col in [(4.9,'Mechanism','Discrete labels + global resampling',ORANGE),(2.9,'Performance','Fewer evaluations or less work per evaluation',BLUE),(.9,'Serving','Existing workers + model-specific contracts',GREEN)]:
    a.text(.4,y,head,fontsize=25,color=col,va='center');box(a,4.8,y-.5,10.5,1,body,col,size=23)
save(f,'15_takeaways')

f,a=canvas()
box(a,.3,5.7,15.3,.75,'Same quantized value; different descriptions of the operation',BLUE,size=23)
box(a,.3,3.95,6.7,1.15,'Uniform scalar quantization\nBin index 10 → binary 1010',size=23)
box(a,8.6,3.95,7,1.15,'HBQ binary decisions\nPath 1010 → same value',ORANGE,size=23)
a.text(7.8,4.52,'=',ha='center',va='center',fontsize=36)
a.text(8,3.35,'Example: x = 0.30, four bits → reconstructed value 0.3125',ha='center',fontsize=22)
box(a,.3,1.7,15.3,.85,'Representation choice: bits / bin indices / other discrete codes',size=22)
box(a,.3,.25,15.3,.85,'Refinement rule: predict → sample → mix → repeat',GREEN,size=24)
arrow(a,8,1.6,8,1.2)
save(f,'16_discussion')

f,a=canvas();box(a,.3,4.8,5.2,1,'Matched workload',BLUE);box(a,10.2,4.8,5.3,1,'Matched quality target',GREEN)
box(a,4.5,2.5,7,1.2,'Compare latency / throughput / memory',ORANGE);arrow(a,3,4.65,6,3.9);arrow(a,12.8,4.65,10,3.9)
a.text(8,1.35,'GPU, resolution, batch, CFG, precision, backend, NFE',ha='center',fontsize=23)
a.text(8,.45,'Our local cross-model performance outcome remains unverified',ha='center',fontsize=22)
save(f,'16_benchmark')

f,a=canvas()
for i,(model,val,col) in enumerate([('GRN-2B',4,ORANGE),('FLUX-dev',12,BLUE),('Qwen-Image',33,BLUE)]):
    a.text(.4,5.6-i*1.7,model,fontsize=24,va='center');box(a,4.3,5.2-i*1.7,val/3.2,.8,'',col);a.text(4.5+val/3.2,5.6-i*1.7,f'{val} s',va='center',fontsize=22)
a.text(8,.35,'Original GRN paper §4.5.4: reported averages, separate protocol',ha='center',fontsize=22)
save(f,'18_original_speed')

sample_source = OUT.parent/'grn_validation/omni_engine_1024.png'
if sample_source.exists():
    shutil.copy2(sample_source, OUT/'local_grn_sample.png')
else:
    assert (OUT/'local_grn_sample.png').exists(), 'Saved GRN sample is missing'
save_data={'h100_table1':[dict(model=n,latency_seconds=t,geneval=g) for n,t,g in data],
           'adherence_comparison':[dict(model=n,geneval=g,dpg_bench=d) for n,g,d in adherence],
           'paired_quality':{'GRN':{'GenEval':.72,'DPG':85.64,'COCO2017_FID':33.59},'FasterGRN':{'GenEval':.71,'DPG':84.73,'COCO2017_FID':32.16}},
           'source':'https://arxiv.org/html/2611.33982v1#S4',
           'latency_ratios':{'GRN_over_SD3':6.55/2.37,'GRN_over_SDXL':6.55/2.84,'FLUX_over_GRN':9.30/6.55,'GRN_over_FasterGRN':6.55/3.23},
           'illustrative_adaptive_budgets':[20,35,50], 'original_paper_latency_seconds':[4,12,33]}
(OUT/'chart_data.json').write_text(json.dumps(save_data,indent=2),encoding='utf-8')
print('Generated',len(list(OUT.glob('*.png'))),'PNG assets')
