"""Comparison of the simulation with the published source data; writes figures and numbers.json."""
from vector_mc import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, json
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'font.family':'serif','mathtext.fontset':'cm','legend.frameon':False,'lines.linewidth':1.4})
BL,OR,GR,GY='#1f5a99','#c8501e','#2e7d4f','#777777'
G=np.load('gold_runs.npz'); O=np.load('other_runs.npz'); P=np.load('published_profiles.npz'); y=G['y']; N={}
A=[0,45,90,135]; H=G['base'].mean(3)[:,0]; nb=len(H); ref=stokes(H,np.pi/2).sum(1).mean(0)[:,0].max()
yd=(np.arange(985)-489)*5/985
def dat(name,k):
    a=P[f'{name}{k}']; a=a[::-1] if name=='spin' else a
    return np.interp(yd,(np.arange(len(a))-(len(a)-1-489 if name=='spin' else 489))*5/985,a)
def at(q): return np.array([q[abs(yd-v)<.05].mean() for v in y])
# ---- Fig 2: profiles, no adjusted parameter
fig,ax=plt.subplots(3,4,figsize=(7.2,5.4),sharex=True)
S={};D={}
for j,a in enumerate(A):
    T=stokes(H,np.radians(a)).sum(1); m=T.mean(0); S[a]=m/ref; e=T[...,3].std(0)/np.sqrt(nb)/ref
    I=dat('int',j+1); s=dat('spin',j+1); dp=dat('dop',j+1); D[a]=(I,s,dp)
    ax[0,j].semilogy(yd,I,color=GY); ax[0,j].semilogy(y,m[:,0]/ref,color=BL,ls='--')
    ax[1,j].plot(yd,I*s,color=GY); ax[1,j].plot(y,m[:,3]/ref,color=BL,ls='--')
    ax[2,j].plot(yd,dp,color=GY); ax[2,j].plot(y,np.sqrt((m[:,1:]**2).sum(1))/m[:,0],color=BL,ls='--')
    ax[0,j].set_title(r'$\psi=%d^\circ$'%a,fontsize=9); ax[0,j].set_ylim(5e-3,1.5); ax[2,j].set_ylim(0,1.02); ax[2,j].set_xlabel('$y$ (mm)'); ax[1,j].axhline(0,color='k',lw=.4)
    if a in(0,90): ax[1,j].set_ylim(-.021,.021)
ax[0,0].set_ylabel('intensity $I$'); ax[1,0].set_ylabel('circular signal $V$'); ax[2,0].set_ylabel('degree of polarization')
ax[0,0].plot([],[],color=GY,label='measured'); ax[0,0].plot([],[],color=BL,ls='--',label='calculated'); ax[0,0].legend(fontsize=6.5,loc='upper left',handlelength=1.6)
fig.tight_layout(); fig.savefig('../Figures/Fig2_profiles.pdf',metadata={'Creator':None,'Producer':None,'CreationDate':None}); plt.close()
N['peaks_sim']={a:float(S[a][:,0].max()) for a in A}; N['peaks_dat']={a:float(D[a][0].max()/D[90][0].max()) for a in A}
w=(abs(y)>1.0)
for a in A:
    Vd=at(D[a][0]*D[a][1]); Id=at(D[a][0]); sg=np.sign(y)
    odd=lambda q:(q-q[::-1])/2
    N[f'wing_V_{a}']=[float((odd(S[a][:,3])*sg)[w].mean()),float((odd(Vd)*sg)[w].mean())]
    N[f'wing_I_{a}']=[float(S[a][w,0].mean()),float(Id[w].mean())]
    N[f'wing_Ipol_{a}']=[float(np.sqrt((S[a][:,1:]**2).sum(1))[w].mean()),float((Id*at(D[a][2]))[w].mean())]
    c=abs(y)<.1; N[f'band_{a}']=dict(s_sim=float((S[a][c,3]/S[a][c,0]).mean()),s_dat=float(at(D[a][1])[c].mean()),dop_sim=float((np.sqrt((S[a][c,1:]**2).sum(1))/S[a][c,0]).mean()),dop_dat=float(at(D[a][2])[c].mean()))
# mirror relation between profiles at psi and -psi
r=[];q=[]
for a,b in((0,0),(90,90),(45,135)):
    f=at(D[a][1]); g=-at(D[b][1])[::-1]; r.append(f-g); q.append(f)
N['mirror_profiles_rms']=[float(np.sqrt(np.mean(np.concatenate(r)**2))),float(np.sqrt(np.mean(np.concatenate(q)**2)))]
# ---- Fig 3: mirror relation on the 19 angles and prediction of the angular sweep
th=P['e1'][:,0]; up=P['e1'][:,1]; lo=P['e2'][:,1]
N['mirror19']=[float(np.sqrt(np.mean((up+lo[::-1])**2))),float(abs(up+lo[::-1]).max()),float(np.sqrt(np.mean(up**2))),float(np.sqrt(np.mean((up+lo)**2)))]
def harm(I0,I45,I90,I135,t): return (I0+I90)/2+(I0-I90)/2*np.cos(2*t)+(I45-I135)/2*np.sin(2*t)
def predict(cut,t,H=H,meas=True):
    R=stokes(H,np.pi/2).sum(1).mean(0)[:,0].max(); u=y>cut
    V=np.array([stokes(H,x).sum(1).mean(0)[u,3].mean() for x in t])/R
    if meas: I=harm(*[at(D[a][0])[u].mean() for a in A],t)
    else: I=np.array([stokes(H,x).sum(1).mean(0)[u,0].mean() for x in t])/R
    return V/I
tt=np.linspace(0,np.pi,91); fig,ax=plt.subplots(1,2,figsize=(7.2,2.7))
ax[0].plot(np.degrees(th),up,'o',ms=4,color=OR,label=r'upper region, $s(\psi)$'); ax[0].plot(np.degrees(th),-lo[::-1],'s',ms=4,mfc='none',color=BL,label=r'lower region, $-s(180^\circ-\psi)$')
ax[1].plot(np.degrees(th),up,'o',ms=4,color=OR,label='measured, upper region'); ax[1].plot(np.degrees(tt),predict(1.,tt),color=BL,label=r'calculated $V$ / measured $I$'); ax[1].plot(np.degrees(tt),predict(1.,tt,meas=False),color=BL,ls=':',label=r'calculated $V$ / calculated $I$')
for x,l in zip(ax,'ab'): x.axhline(0,color='k',lw=.4); x.set_xlabel(r'input polarization angle $\psi$ (deg)'); x.set_ylabel('circular contrast $s$'); x.legend(fontsize=6.5); x.set_title('(%s)'%l,loc='left',fontsize=9); x.set_xticks(range(0,181,45))
fig.tight_layout(); fig.savefig('../Figures/Fig3_angles.pdf',metadata={'Creator':None,'Producer':None,'CreationDate':None}); plt.close()
for c in(.8,1.,1.2):
    p=predict(c,th); N[f'sweep_rms_cut{c}']=float(np.sqrt(np.mean((p-up)**2)))
N['sweep_amp']=[float(predict(1.,th).max()),float(up.max()),float(predict(1.,th).min()),float(up.min())]; N['sweep_rms_calcI']=float(np.sqrt(np.mean((predict(1.,th,meas=False)-up)**2)))
for k in('D190','D210','half','dilute','NA02'):
    Hk=G[k].mean(3)[:,0]; N['variant_'+k]=dict(s0=float(predict(1.,[0.],Hk)[0]),s90=float(predict(1.,[np.pi/2],Hk)[0]),raw0=float(predict(1.,[0.],Hk,False)[0]))
# ---- Fig 4: orders and focus
M=stokes(H,0.).mean(0)/ref; I=M[...,0]; tot=I.sum(0); fig,ax=plt.subplots(1,3,figsize=(7.2,2.5))
for o,(c,l) in enumerate(((GY,'1'),(BL,'2'),(OR,'3'))): ax[0].plot(y,I[o]/tot,color=c,label='order '+l)
ax[0].plot(y,I[3:].sum(0)/tot,color=GR,label=r'order $\geq4$'); ax[0].set_ylabel('share of intensity'); ax[0].legend(fontsize=6.3)
ax[1].plot(y,M[0,:,3]*1e3,color=GY,label='order 1'); ax[1].plot(y,M[1,:,3]*1e3,color=BL,label='order 2'); ax[1].plot(y,M[2:,:,3].sum(0)*1e3,color=OR,label=r'order $\geq3$'); ax[1].set_ylabel(r'$V\times10^{3}$ ($\psi=0$)'); ax[1].legend(fontsize=6.3)
F=np.array((-24,-12,-6,0,6,12,24)); X=stokes(G['focus'],0.)[:,:,:,0]
def foc(lo_,hi):
    s=(y>lo_)&(y<hi); t=(y<-lo_)&(y>-hi); a=X[...,s,:].sum(3)+X[...,t,:].sum(3); d=X[...,s,3].sum(3)-X[...,t,3].sum(3)
    return a,d
a,d=foc(1.,2.); p1=d[:,:,0]/a[:,:,0,0]; pm=d[:,:,1:].sum(2)/a[:,:,1:,0].sum(2)
ax[2].errorbar(F,p1.mean(0),p1.std(0)/nb**.5,color=GY,marker='o',ms=3,label='order 1'); ax[2].errorbar(F,pm.mean(0),pm.std(0)/nb**.5,color=BL,marker='s',ms=3,label=r'orders $\geq2$'); ax[2].set_xlabel('focal-plane position $F$ (mm)'); ax[2].set_ylabel(r'$V/I$ within group, $1<|y|<2$ mm'); ax[2].legend(fontsize=6.3,loc='center right'); ax[2].axhline(0,color='k',lw=.4)
for x in ax[:2]: x.set_xlabel('$y$ (mm)')
for x,l in zip(ax,'abc'): x.set_title('(%s)'%l,loc='left',fontsize=9)
fig.tight_layout(); fig.savefig('../Figures/Fig4_orders.pdf',metadata={'Creator':None,'Producer':None,'CreationDate':None}); plt.close()
g=lambda lo_,hi:[float(I[o][(abs(y)>lo_)&(abs(y)<hi)].sum()/tot[(abs(y)>lo_)&(abs(y)<hi)].sum()) for o in range(3)]
N['share_band']=g(0,.3); N['share_wing']=g(1.,2.5); u=y>1.; N['V_share_orders_wing']=[float(M[o,u,3].sum()/M[:,u,3].sum()) for o in range(3)]
N['focus']=dict(p1=p1.mean(0).tolist(),pm=pm.mean(0).tolist(),share1=(a[:,:,0,0]/a[...,0].sum(2)).mean(0).tolist())
# defocus law check in the band: slope from polarization sweep
Mi=mie(200,.172+3.5j); i=len(Mi['S1'])//2; s1,s2=Mi['S1'][i],Mi['S2'][i]; ax_=2*(s2*np.conj(s1)).imag/abs(s2)**2; N['a_x']=float(ax_); N['ratio_S2_S1_sq']=float(abs(s2/s1)**2); N['mu_gold']=G['base_mu'].tolist()
R2=(.05/1.33)**2; N['law_check']=[]
for lo_,hi in((.3,.6),):
    a,d=foc(lo_,hi); ps=(d[:,:,0]/a[:,:,0,0]).mean(0); s=(y>lo_)&(y<hi); ym=(a[:,3,0,0].mean()*0+np.average(y[s],weights=X[:,3,0][:,s,0].mean(0)))
    for f,pp in zip(F,ps): N['law_check'].append([int(f),float(pp),float(ax_*f*R2*ym/.6**2)])
# ---- Fig 5: displaced plane and concentration series
fig,ax=plt.subplots(1,2,figsize=(7.2,2.6)); yy=(np.arange(60)+.5)/60*6-3; win=(abs(yy)>1.75)&(abs(yy)<2.25); lab=['$2.40+0.10i$','$2.34+0.20i$','$2.70+0.30i$']; N['chen']={}
for i in range(3):
    v=[];v0=[]
    for na in(.05,.1,.15):
        T=stokes(O[f'ch{i}_{na}'],0.)[...,0].mean(3).mean(0)[...,win].sum(-1); v0.append(T[0,0]/T[0].sum()); v.append(T[1,0]/T[1].sum())
    N['chen'][lab[i]]=[list(map(float,v0)),list(map(float,v))]
    ax[0].plot((.05,.1,.15),v,'o-',ms=3.5,color=(BL,OR,GR)[i],label=lab[i]+', plane at 12 mm'); ax[0].plot((.05,.1,.15),v0,'o--',ms=3.5,mfc='w',color=(BL,OR,GR)[i],label=lab[i]+', in focus')
ax[0].set_xlabel('numerical aperture'); ax[0].set_ylabel('first-order share of intensity\nat $|y|=2w$'); ax[0].legend(fontsize=5.8,ncol=1); ax[0].set_ylim(0,1.35); ax[0].set_yticks([0,.25,.5,.75,1])
c=P['c'][:,0]; pk=P['ed2a'].max(1); r2=P['c'][:,3]/pk; r1=P['c'][:,1]/pk
ax[1].plot(c,r2,'o-',color=BL,ms=4,label='region 2'); ax[1].plot(c,r1,'s-',color=OR,ms=4,label='region 1'); ax[1].plot(c[:4],r2[0]*c[:4]/c[0],color='k',ls=':',lw=1,label='proportional to concentration'); ax[1].axhline(r2[0],color=GY,ls='--',lw=1,label='constant (first-order tail)')
ax[1].set_xlabel(r'concentration ($10^{8}$ cm$^{-3}$)'); ax[1].set_ylabel('region-to-band intensity ratio'); ax[1].legend(fontsize=6.3); ax[1].set_ylim(0,.72)
for x,l in zip(ax,'ab'): x.set_title('(%s)'%l,loc='left',fontsize=9)
fig.tight_layout(); fig.savefig('../Figures/Fig5_plane_conc.pdf',metadata={'Creator':None,'Producer':None,'CreationDate':None}); plt.close()
N['conc_ratio2']=(r2/r2[0]).tolist(); N['conc_ratio1']=(r1/r1[0]).tolist(); N['conc']=c.tolist()
# unpolarized input (this map has its own pixel count over the same field)
T=(H[...,0,:]+H[...,1,:]).sum(1).mean(0)/2; m5=P['spin5']; y5=2.5-(np.arange(len(m5))+.5)*5/len(m5)
N['unpol']=[float((T[u,3].mean()/ref)/at(dat('int',5))[u].mean()*D[90][0].max()),float(m5[y5>1].mean()),float(m5[y5<-1].mean())]
json.dump(N,open('numbers.json','w'),indent=1); print(json.dumps(N,indent=None))
