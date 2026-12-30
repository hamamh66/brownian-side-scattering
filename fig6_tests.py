"""Figure 6: angular law of the gold signal and averaging error in the magnetite maps."""
import json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'font.family':'serif','mathtext.fontset':'cm','legend.frameon':False,'lines.linewidth':1.4})
BL,OR='#1f5a99','#c8501e'; R=json.load(open('angular_tests.json')); N=json.load(open('numbers.json')); a=R['series']; t=np.linspace(0,np.pi,181)
B=np.c_[np.ones_like(t),np.cos(2*t),np.sin(2*t)]; f,ax=plt.subplots(1,2,figsize=(7.2,2.7))
ax[0].plot(np.degrees(a['psi']),np.array(a['signal'])*1e3,'o',ms=4,color=OR,label='19-angle series'); ax[0].plot(np.degrees(t),1e3*B@a['coef'],color=OR,lw=.9,label='linear law')
ax[0].plot(np.degrees(t),1e3*B@a['model'],color=BL,ls='--',label='calculated'); ax[0].plot([0,45,90,135],[1e3*N['wing_V_%d'%k][1] for k in (0,45,90,135)],'kx',ms=6,label='four maps')
ax[0].axhline(0,color='k',lw=.4); ax[0].set_xticks(range(0,181,45)); ax[0].set_ylim(-6.3,6.3); ax[0].set_xlabel(r'input polarization angle $\psi$ (deg)'); ax[0].set_ylabel(r'odd circular signal ($10^{-3}$)'); ax[0].legend(fontsize=6.5,loc='upper center')
c=[m['conc'] for m in R['maps']]
ax[1].fill_between(c,[100*min(m[k]['rel'] for k in('1.25','1.5','1.75')) for m in R['maps']],[100*max(m[k]['rel'] for k in('1.25','1.5','1.75')) for m in R['maps']],color=BL,alpha=.18,lw=0)
ax[1].plot(c,[100*m['1.5']['rel'] for m in R['maps']],'o-',ms=4,color=BL); ax[1].axhline(0,color='k',lw=.4); ax[1].set_ylim(-15,15)
ax[1].set_xlabel(r'concentration ($10^{8}$ cm$^{-3}$)'); ax[1].set_ylabel(r'$W[C]/W[\overline{V}]$ (%)')
for x,l in zip(ax,'ab'): x.set_title('(%s)'%l,loc='left',fontsize=9)
f.tight_layout(); f.savefig('../Figures/Fig6_tests.pdf',metadata={'Creator':None,'Producer':None,'CreationDate':None})
