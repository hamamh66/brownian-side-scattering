"""Test of intensity mixtures against the two oblique inputs and against a one-parameter background."""
import json,os,numpy as np
from vector_mc import *
AU=0.172+3.50j
if not os.path.exists('oblique_runs.npz'):
    H={}
    for w in (.60,1.2,1.8,2.4,3.6,6.0):
        R=simulate(200,AU,5.66e8,w=w,ny=50,nord=3,nb=20,nph=2_000_000); H['w%.1f'%w]=R['H'][:,0,:,0]; print('run w=%.1f mm'%w,flush=True)
    np.savez_compressed('oblique_runs.npz',**H)
H=np.load('oblique_runs.npz'); P=np.load('published_profiles.npz')
y=(np.arange(50)+.5)/50*5-2.5; wing=abs(y)>1; sg=np.sign(y); d=(np.arange(985)-489)*5/985; A=(0,45,90,135)
at=lambda q:np.array([q[abs(d-v)<.05].mean() for v in y])
D={}
for j,a in enumerate(A,1):
    I=P[f'int{j}']; s=np.interp(d,(np.arange(985)-495)*5/985,P[f'spin{j}'][::-1]); D[a]=np.array([at(I),at(I*s),at(P[f'dop{j}'])])
def prof(h):                                   # h: order,y,input,Stokes -> per angle I,V,DoP and first-order share
    pk=stokes(h,np.pi/2).sum(0)[24:26,0].mean(); return h/pk
def curves(h,g):
    o={}
    for a in A:
        T=stokes(h,np.radians(a)); S=T.sum(0)*(1-g); S[:,0]+=g
        o[a]=(S[:,0],S[:,3],np.sqrt((S[:,1:]**2).sum(1))/S[:,0],T[0,:,0]*(1-g),T[0,:,3]*(1-g))
    return o
J=lambda q,m:q[m].mean()
def mix(n,b,g,wd): return ((1-b-g)*n+b*wd)/(1-g)
def fit(n,wd,m):
    u=np.array([J(curves(n,0)[a][0],m) for a in(0,90)]); v=np.array([J(curves(wd,0)[a][0],m) for a in(0,90)]); t=np.array([J(D[a][0],m) for a in(0,90)])
    b,g=np.linalg.solve(np.array([v-u,1-u]).T,t-u); g1=((t-u)@(1-u))/((1-u)@(1-u)); return b,g,g1
rms=lambda c,k,m,ang:np.sqrt(np.mean([(c[a][k][m]-D[a][k][m])**2 for a in ang]))
out={}
n=prof(H['w0.6'].mean(0)); inn=wing&(abs(y)<1.74); outr=abs(y)>1.76
def report(nm,c,extra={}):
    r=dict(extra); r['J']=[J(c[a][0],wing) for a in A]; r['Vodd']=[float((c[a][1]*sg)[wing].mean()) for a in A]; r['Veven']=[J(c[a][1],wing) for a in A]
    r['dop']=[J(c[a][2],wing) for a in A]
    if len(c[0])>3: r['share1_I']=[J(c[a][3],wing)/J(c[a][0],wing) for a in A]; r['V1even']=[J(c[a][4],wing) for a in A]
    r={k:(np.round(v,5).tolist() if not isinstance(v,float) else round(v,5)) for k,v in r.items()}; out[nm]=r; print(nm); [print('   ',k,v) for k,v in r.items()]
report('data',D)
report('reference',curves(n,0))
b,g,g1=fit(n,prof(H['w2.4'].mean(0)),wing); report('background only',curves(n,g1),dict(g=float(g1)))
for k in sorted(set(H.files)-{"w0.6"}):
    wd=prof(H[k].mean(0)); b,g,g1=fit(n,wd,wing); c=curves(mix(n,b,g,wd),g); report('halo '+k,c,dict(beta=float(b),g=float(g),rmsI=float(rms(c,0,wing,(0,90))),rmsI_oblique=float(rms(c,0,wing,(45,135)))))
wd=prof(H['w2.4'].mean(0))
for nm,tr,te in(('fit inner, test outer',inn,outr),('fit outer, test inner',outr,inn)):
    b,g,g1=fit(n,wd,tr); r=[rms(c,0,te,(0,90)) for c in(curves(n,0),curves(n,g1),curves(mix(n,b,g,wd),g))]; out[nm]=[float(x) for x in r]
    print(nm,'I rms: reference %.4f, background only %.4f, halo+background %.4f'%tuple(r))
json.dump(out,open('oblique_test.json','w'),indent=1)
# ---- share of singly scattered light implied by the even oblique signal
raw=lambda k:H[k].mean(0); pk=lambda h:stokes(h,np.pi/2).sum(0)[24:26,0].mean()
b,g,g1=fit(n,wd,wing); c=curves(mix(n,b,g,wd),g); ref=curves(n,0)
f=b*pk(raw('w0.6'))/(b*pk(raw('w0.6'))+(1-b-g)*pk(raw('w2.4')))
ev=lambda c,k=1:(c[135][k]-c[45][k])/2                      # antisymmetrized in psi; even in y by the mirror relation
E=dict(data=ev(D)[wing].mean(),reference=ev(ref)[wing].mean(),halo=ev(c)[wing].mean(),halo_order1=ev(c,4)[wing].mean())
t1=np.degrees(P['e1'][:,0]); s_even=(P['e1'][:,1]+P['e2'][:,1])/2; i45,i135=[np.interp(a,t1,s_even) for a in(45,135)]
Jd={a:J(D[a][0],wing) for a in A}; E['series']=(Jd[135]*i135-Jd[45]*i45)/2
Jo=(Jd[45]+Jd[135])/2; c1=E['halo_order1']/J(c[45][3],wing); hi=E['halo']-E['halo_order1']
band=np.mean([abs(D[a][1]/D[a][0])[24:26].mean() for a in(45,135)])/np.mean([abs(ref[a][1]/ref[a][0])[24:26].mean() for a in(45,135)])
for k in('data','series'):
    E['share_'+k]=(E[k]-hi)/(c1*Jo); E['share_band_'+k]=(E[k]-hi)/(c1*band*Jo)
E.update(contrast_order1=c1,higher=hi,band_ratio=band,halo_power=f,pedestal=g,share_ref=J(ref[45][3],wing)/J(ref[45][0],wing),share_halo=J(c[45][3],wing)/J(c[45][0],wing))
def jk(k):
    a=H['w0.6'];z=H[k];N=len(a);v=[]
    for i in range(N):
        x=prof((a.sum(0)-a[i])/(N-1));q=prof((z.sum(0)-z[i])/(N-1));bb,gg,_=fit(x,q,wing);v.append([ev(curves(x,0))[wing].mean(),ev(curves(mix(x,bb,gg,q),gg))[wing].mean()])
    return np.std(v,0)*np.sqrt(N-1)
E['se_reference'],E['se_halo']=jk('w2.4'); wd=prof(raw('w2.4'))
# orders: odd axial signal versus even oblique signal
T0=stokes(mix(n,b,g,wd)*(1-g),0.); E['odd_axial_order1']=float((T0[0,:,3]*sg)[wing].mean()/(T0.sum(0)[:,3]*sg)[wing].mean()); E['odd_axial_order2']=float((T0[1,:,3]*sg)[wing].mean()/(T0.sum(0)[:,3]*sg)[wing].mean())
E={k:float(v) for k,v in E.items()}; out['even']=E; print({k:round(v,5) for k,v in E.items()}); json.dump(out,open('oblique_test.json','w'),indent=1)
import sys
if '--no-plot' in sys.argv: sys.exit(0)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'font.family':'serif','mathtext.fontset':'cm','legend.frameon':False,'lines.linewidth':1.4})
BL,OR,GY='#1f5a99','#c8501e','#777777'; fig,ax=plt.subplots(1,2,figsize=(7.2,2.7)); sy=lambda q:((q+q[::-1])/2)[25:]; Y=y[25:]; m=Y>.95
ax[0].semilogy(Y[m],1e3*sy(ev(D))[m],'o',ms=3.5,color=GY,label='published profiles'); ax[0].semilogy(Y[m],1e3*sy(ev(ref))[m],'--',color=BL,label='reference'); ax[0].semilogy(Y[m],1e3*sy(ev(c))[m],color=OR,label='halo + background')
ax[0].set_xlabel('$|y|$ (mm)'); ax[0].set_ylabel(r'even signal at $45^\circ$, $135^\circ$ ($10^{-3}$)'); ax[0].legend(fontsize=6.5)
o1=lambda c,k:np.array([J(c[a][k],wing) for a in A])
lab=['reference','halo + back-\nground','profiles','19-angle\nseries']; v=[E['share_ref'],E['share_halo']]
ax[1].bar([0,1],100*np.array(v),color=[BL,OR],width=.6)
for x,k in((2,'data'),(3,'series')): ax[1].bar(x,100*(E['share_band_'+k]-E['share_'+k]),bottom=100*E['share_'+k],color=GY,width=.6)
ax[1].set_xticks(range(4)); ax[1].set_xticklabels(lab,fontsize=7); ax[1].set_ylim(0,12); ax[1].set_ylabel('singly scattered light outside\nthe beam (% of intensity)')
for x,l in zip(ax,'ab'): x.set_title('(%s)'%l,loc='left',fontsize=9)
fig.tight_layout(); os.makedirs('../Figures',exist_ok=True); fig.savefig('../Figures/Fig8_even.pdf',metadata={'Creator':None,'Producer':None,'CreationDate':None})
