import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import Rectangle, Ellipse
plt.rcParams.update({'font.size':8,'font.family':'serif','mathtext.fontset':'cm'})
BL,OR,GY='#1f5a99','#c8501e','#777777'
fig,ax=plt.subplots(1,2,figsize=(7.2,2.9))
a=ax[0]; a.add_patch(Rectangle((-5,-3.2),10,6.4,fc='#eef4fa',ec='k',lw=.8)); a.add_patch(plt.Circle((0,0),.75,fc='#f3c3a8',ec=OR,lw=1))
rng=np.random.default_rng(3); p=rng.uniform((-4.8,-3),(4.8,3),(70,2)); a.plot(*p.T,'.',ms=2,color=GY)
a.text(0,-1.25,'laser along $z$',ha='center',color=OR,fontsize=7.5,bbox=dict(fc='#eef4fa',ec='none',pad=1))
a.add_patch(Ellipse((8.2,0),.7,4.2,fc='#cfe0f0',ec=BL)); a.add_patch(Rectangle((11.2,-1.9),.35,3.8,fc='k')); a.text(8.2,2.5,'lens',ha='center'); a.text(11.4,2.5,'camera',ha='center')
def ar(a,p,q,c,ls='-'): a.annotate('',q,p,arrowprops=dict(arrowstyle='-|>',color=c,lw=1.3,ls=ls,shrinkA=0,shrinkB=0))
ar(a,(.1,.2),(7.9,.8),GY); a.text(6.3,-.1,'order 1',color=GY,fontsize=7,ha='center')
ar(a,(-.2,.3),(-1.6,2.5),BL); ar(a,(-1.6,2.5),(7.9,1.6),BL); a.text(6.3,1.12,'order 2',color=BL,fontsize=7,ha='center')
ar(a,(-6.6,-3),(-6.6,-1.2),'k'); ar(a,(-6.6,-3),(-4.9+.1-.6,-3),'k'); a.text(-6.6,-1.0,'$y$',ha='center'); a.text(-5.9,-3.75,'$x$',ha='center')
a.set_xlim(-7.4,12.2); a.set_ylim(-4,3.6); a.set_aspect('equal'); a.axis('off'); a.set_title('(a)',loc='left',fontsize=9)
b=ax[1]
for y0,lab,F in ((1.9,'in focus',0.),(-1.9,'displaced plane',3.2)):
    b.plot([-.3,7],[y0,y0],color='k',lw=.4,ls=':'); b.add_patch(plt.Circle((0,y0),.16,fc=OR,ec='none'))
    b.plot([F,F],[y0-1.35,y0+1.35],color='k',lw=1.2); b.text(F,y0+1.45,'focal plane' ,ha='center',fontsize=7)
    for s,c in ((1,OR),(-1,BL)):
        b.fill([0,7,7],[y0,y0,y0+s*1.25],color=c,alpha=.28,lw=0); b.text(6.2,y0+s*.45-.08,'$V>0$' if s>0 else '$V<0$',color=c,ha='center',fontsize=7.5)
    b.text(-.55,y0,lab,ha='right',va='center',fontsize=8)
b.text(7.35,1.9,'halves overlap:\n$V$ cancels',fontsize=7.5,va='center'); b.text(7.35,-1.9,'halves separate:\n$V$ appears',fontsize=7.5,va='center')
b.set_xlim(-3.6,11); b.set_ylim(-3.6,3.8); b.axis('off'); b.set_title('(b)',loc='left',fontsize=9)
fig.tight_layout(); fig.savefig('../Figures/Fig1_geometry.pdf',metadata={'Creator':None,'Producer':None,'CreationDate':None})
