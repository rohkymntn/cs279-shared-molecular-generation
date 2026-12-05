# Plot archived measurements and molecular structure renders.
from pathlib import Path
import json,shutil,zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyBboxPatch,FancyArrowPatch
P=Path(__file__).resolve().parent
D=P/'data';F=P/'figures';D.mkdir(exist_ok=True);F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Arial','font.size':9,'axes.titlesize':9,'axes.labelsize':9,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6})
BLUE='#2676a5';TEAL='#25998a';ORANGE='#ca7540';GRAY='#78848b'
def save(fig,name):
 for ext in ['pdf','svg','png']:fig.savefig(F/f'{name}.{ext}',dpi=240)
 plt.close(fig)
def label(ax,s,title):
 ax.set_title(title,loc='left',fontweight='bold',pad=8)
 ax.text(-.10,1.09,s,transform=ax.transAxes,fontweight='bold',fontsize=11)
# Architecture drawn from the archived SharedMultiflow implementation.
f=plt.figure(figsize=(6.5,3.75))
a=f.add_axes([.035,.45,.94,.52]);a.axis('off');a.set(xlim=(-.015,1.01),ylim=(0,1))
def box(x,y,w,h,text,color='#f6f7f8',fs=9):
 a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.007,rounding_size=.018',linewidth=.7,edgecolor='#39424a',facecolor=color,zorder=2))
 a.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs,zorder=3)
def arrow(x,y,xx,yy):
 a.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle='-|>',mutation_scale=9,lw=.8,color='#39424a',zorder=1))
a.text(-.02,.97,'A',weight='bold',fontsize=11)
# Text path. The encoder is frozen; the shared transformer is fine-tuned.
a.text(.085,.85,'Text prompt',ha='center',va='center',fontsize=9)
box(.205,.755,.19,.19,'T5 encoder\n(frozen)','#f0f0f0')
arrow(.16,.85,.20,.85)
a.add_patch(Rectangle((.445,.115),.295,.88,fill=False,lw=.8,linestyle=(0,(4,3)),edgecolor='#78848b'))
a.text(.592,.935,'Shared transformer',ha='center',va='center',weight='bold',fontsize=9)
box(.465,.68,.255,.18,'Text cross-attention','#e3edf6')
box(.465,.425,.255,.18,'Spatial attention','#e3edf6')
box(.465,.17,.255,.18,'Sequence attention\n+ MLP','#e3edf6')
arrow(.397,.85,.46,.77);arrow(.593,.68,.593,.605);arrow(.593,.425,.593,.35)
# Molecular state path.
box(.005,.405,.17,.22,'Noisy residues\nand ligand atoms','#edf2f7')
box(.005,.105,.17,.22,'Fixed molecular\ncontext','#f6f7f8')
box(.215,.405,.18,.22,'Token + pair\nembeddings','#f6f7f8')
arrow(.177,.515,.21,.515)
a.plot([.09,.09,.197,.197],[.325,.355,.355,.515],color='#39424a',lw=.8,zorder=1)
a.plot([.395,.42,.42],[.515,.515,.77],color='#39424a',lw=.8,zorder=1);arrow(.42,.77,.46,.77)
# Separate prediction heads after the shared stack.
box(.795,.56,.197,.24,'Amino acids\nBackbone frames','#e3edf6')
box(.795,.15,.197,.24,'Elements + bonds\nAtom coordinates','#e5f2ed')
a.plot([.722,.765,.765],[.26,.26,.68],color='#39424a',lw=.8,zorder=1)
arrow(.765,.68,.79,.68);arrow(.765,.27,.79,.27)
a.text(.592,.045,'Repeat across blocks',ha='center',va='center',fontsize=9)
items=[('protein_overlay_000.png','B','Generated Protein\n(Alpha Helices)','Backbone RMSD 0.83 Å'),('protein_overlay_007.png','C','Generated Protein\n(Alpha + Beta)','Backbone RMSD 0.92 Å'),('ligand_free_001.png','D','Generated\nsmall molecule','Chemical geometry passed')]
for i,(img,l,t,metric) in enumerate(items):
 ax=f.add_axes([.025+i*.33,.05,.30,.285]);ax.imshow(plt.imread(P/'assets'/img));ax.axis('off');ax.set_title(t,fontweight='bold',fontsize=9,pad=5);ax.text(-.02,1.30,l,transform=ax.transAxes,weight='bold',fontsize=11);ax.text(.5,-.085,metric,ha='center',transform=ax.transAxes,fontsize=9)
save(f,'figure1_model_structures')
# Measured outcomes. Explicit count labels retain every attempted generation.
f=plt.figure(figsize=(5.5,5.4))
a=f.add_axes([.27,.75,.67,.17]);labels=['Protein alone','Small molecule alone','Protein with protein partner','Protein with ligand partner','Ligand with protein partner'];counts=[29,50,4,8,0];ns=[32,64,16,16,16]
for i,(k,n) in enumerate(zip(counts,ns)):
 z=1.96;q=k/n;den=1+z*z/n;mid=(q+z*z/(2*n))/den;half=z*np.sqrt(q*(1-q)/n+z*z/(4*n*n))/den
 a.errorbar(100*q,4-i,xerr=[[100*(q-mid+half)],[100*(mid+half-q)]],fmt='o',ms=4,color=BLUE if i in [0,2,3] else TEAL,capsize=2);a.text(104,4-i,f'{k}/{n}',va='center',fontsize=8)
a.set(yticks=range(5),yticklabels=labels[::-1],xlim=(-3,123),ylim=(-.5,4.5),xticks=[0,50,100],xlabel='Passing structures (%)');a.tick_params(axis='y',length=0,labelsize=8);label(a,'A','Generation quality')
b=f.add_axes([.18,.455,.78,.12]);df=pd.read_csv(D/'size_context_source_data.csv')
for y,stage in enumerate(['Before','After']):
 for x,(size,context) in enumerate([(s,c) for s in ['small','large'] for c in ['none','correct','wrong']]):
  v=int(df[(df.stage==stage)&(df['size']==size)&(df.context==context)].iloc[0].chemistry_geometry)
  b.add_patch(Rectangle((x,y),1,1,facecolor=plt.cm.Blues(.03+.4*v/16),edgecolor='black',lw=.5));b.text(x+.5,y+.5,f'{v}/16',ha='center',va='center',fontsize=8)
b.set(xlim=(0,6),ylim=(2,0),xticks=np.arange(6)+.5,xticklabels=['Omitted','Original','Different']*2,yticks=[.5,1.5],yticklabels=['Before','After']);b.tick_params(length=0,pad=3,labelsize=8);b.axvline(3,color='black',lw=1);b.set_xlabel('Protein supplied during generation',labelpad=3);b.text(1.5,-.18,'9 heavy atoms',ha='center',fontsize=8);b.text(4.5,-.18,'12 to 62 heavy atoms',ha='center',fontsize=8);f.text(.18,.64,'Ligand geometry before and after further training',weight='bold',fontsize=9);f.text(.10,.64,'B',weight='bold',fontsize=11)
c=f.add_axes([.20,.09,.26,.14]);c.barh([1,0],[15,0],height=.5,color=[GRAY,ORANGE]);c.set(yticks=[1,0],yticklabels=['Experimental','Generated'],xlim=(0,19),xticks=[0,8,16],xlabel='Ligands passing all checks');c.tick_params(axis='y',labelsize=8);c.text(15.3,1,'15/16',va='center',fontsize=8);c.text(.5,0,'0/16',va='center',fontsize=8);f.text(.10,.295,'Fit within the\ncomplete protein',weight='bold',fontsize=9);f.text(.04,.32,'C',weight='bold',fontsize=11)
d=f.add_axes([.65,.09,.30,.14]);m=json.load(open(D/'prompt_metrics.json'));conds=m['ligand']['conditions'];x=np.arange(3);exact=[conds[k]['exact_composition'] for k in ['oxygen','nitrogen','carbon']];valid=[conds[k]['exact_and_raw_posebusters'] for k in ['oxygen','nitrogen','carbon']]
d.bar(x-.16,exact,width=.30,color=TEAL,label='Composition');d.bar(x+.16,valid,width=.30,color=BLUE,label='Also valid geometry');d.set(xticks=x,xticklabels=['7C, 2O','7C, 2N','9C'],ylim=(0,18),yticks=[0,8,16],ylabel='Passing attempts',xlabel='Requested elements');d.tick_params(axis='x',labelsize=8);d.legend(frameon=False,fontsize=7,loc='lower center',bbox_to_anchor=(.5,1.03),ncol=1);f.text(.65,.34,'Text control',weight='bold',fontsize=9);f.text(.58,.34,'D',weight='bold',fontsize=11)
save(f,'figure2_results')
f,axs=plt.subplots(1,2,figsize=(5.5,2.4),layout='constrained')
for ax,file,title,ylabel,col,l in [(axs[0],'pairwise_sequence_identity.csv','Similarity among\ngenerated proteins','Sequence pairs',BLUE,'A'),(axs[1],'nearest_project_training_sequence.csv','Similarity to\ntraining proteins','Generated proteins',TEAL,'B')]:
 df=pd.read_csv(D/file);ax.hist(100*df.identity,bins=np.arange(0,61,5),color=col,edgecolor='black',linewidth=.5);ax.set(xlim=(0,60),xlabel='Sequence identity (%)',ylabel=ylabel);label(ax,l,title)
save(f,'figureS1_sequence_similarity')
