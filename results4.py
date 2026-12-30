"""Numerical checks for Version 4. Requires only NumPy and the bundled arrays."""
import numpy as np,json
P=np.load('published_profiles.npz');N=json.load(open('numbers.json'))
angles=(0,45,90,135)
y=(np.arange(50)+.5)/50*5-2.5
d=(np.arange(985)-489)*5/985
pos=y>1;wing=abs(y)>1
def at(q):return np.array([q[abs(d-v)<.05].mean() for v in y])
def pair(i,s,v):
    ie=(i+i[::-1])/2;io=i-ie;se=(s+s[::-1])/2;so=s-se
    av=lambda x:x[pos].mean()
    return np.array([av(ie*so),av(io*se),av((v-v[::-1])/2)-av(ie*so)-av(io*se),av((v-v[::-1])/2)])
R={'parity':{},'normalization':{},'tests':{}}
for j,a in enumerate(angles,1):
    I=P['int'+str(j)];s=np.interp(d,(np.arange(985)-495)*5/985,P['spin'+str(j)][::-1])
    q=pair(at(I),at(s),at(I*s))
    assert abs(q[-1]-N['wing_V_'+str(a)][1])<1e-10
    R['parity'][a]=q.tolist()
    print('parity',a,q*1000)
t=P['e1'][:,0];odd=(P['e1'][:,1]-P['e2'][:,1])/2
J=np.array([N['wing_I_'+str(i)][1] for i in angles])
A=np.c_[np.ones_like(t),np.cos(2*t),np.sin(2*t)]
m=(N['wing_V_0'][0]-N['wing_V_90'][0])/2
for tag,b in zip(('axial','pooled','oblique'),[J[::2].mean(),J.mean(),J[1::2].mean()]):
    q=odd*(A@[b,(J[0]-J[2])/2,(J[1]-J[3])/2])
    c=np.linalg.lstsq(A,q,rcond=None)[0];amp=np.linalg.norm(c[1:])
    val=[b,amp,100*np.mean((A@c-q)**2)**.5/amp,100*(1-m/amp)]
    print(tag,val);R['normalization'][tag]=val
    if tag=='axial':
        for a in angles:
            print('fit',a,c@[1,np.cos(np.radians(2*a)),np.sin(np.radians(2*a))])
H=dict(np.load('mechanisms.npz'))
def stats(h):
    ref=h[1,:,24:26,0].sum()/2
    h=h/ref;S=h.sum(1)
    v=lambda a:(a[:,wing,3]*np.sign(y[wing])).mean(1)
    pol=np.linalg.norm(S[:,:,1:],axis=-1)
    return np.r_[S[:,wing,0].mean(1),v(S),pol[:,wing].mean(1), (pol[:,24:26]/S[:,24:26,0]).mean(1),v(h[:,1])[0]/v(S)[0]]
def calc(tag,h):
    avg=h.mean(0);n=len(h)
    v=stats(avg);se=np.std([stats((n*avg-i)/(n-1)) for i in h],axis=0)*np.sqrt(n-1)
    R['tests'][tag]=[v.tolist(),se.tolist()]
    print(tag,np.round(v*1000,4),'SE',np.round(se*1000,4))
for tag,h in H.items():calc(tag,h)
B=H['reference'];W=H['wide'];data=J[::2]
def optimize(a,b):
    # interpolation in normalized profile space and equivalent incident fraction
    u=stats(a.mean(0))[:2];v=stats(b.mean(0))[:2]
    f=np.clip((data-u)@(v-u)/((v-u)@(v-u)),0,1)
    peak=lambda h:h.mean(0)[1,:,24:26,0].sum()
    return f*peak(a)/((1-f)*peak(b)+f*peak(a))
f=optimize(B,W);R['halo_fraction']=f;print('halo',f)
calc('halo05',.95*B+.05*W);calc('halo_fit',(1-f)*B+f*W)
# Imaging examples. Broad blur uses a finite recorded strip, zero exterior.
kernel=np.exp(-.5*((y[:,None]-y)/1.)**2)*.1/np.sqrt(2*np.pi)
blur=np.einsum('ij,bpojv->bpoiv',kernel,B)
g=optimize(B,blur);R['blur_fraction']=g;print('blur',g)
calc('blur_fit',(1-g)*B+g*blur)
target=np.array([N['band_'+str(i)]['dop_dat'] for i in [0,90]])
initial=stats(B.mean(0))[6:8];eta=(target@initial)/(initial@initial)
print('eta',eta);R['eta']=eta
depol=B.copy();depol[...,1:]*=eta;calc('depol',depol)
targetV=np.array([N['wing_V_'+str(i)][1] for i in [0,90]])
targetP=np.array([N['wing_Ipol_'+str(i)][1] for i in [0,90]])
R['data']=np.r_[data,targetV,targetP,target].tolist()
print('target',R['data'])
json.dump(R,open('v4.json','w'),indent=2)
# Fit the two intensity means only. The background is constant across y and both inputs.
# Pre-normalization is relative to the peak of the narrow component.
def peak(h):return h[1,:,24:26,0].sum()/2
def mixed(a,b,pars=None):
    pa=peak(a);pb=peak(b);x=a/pa;z=b/pb
    if pars is None:
        u=stats(x)[:2];v=stats(z)[:2]
        beta,gamma=np.linalg.solve(np.array([v-u,1-u]).T,data-u)
        alpha=1-beta-gamma
        if min(alpha,beta,gamma)<0:raise ValueError('nonphysical mixture')
        frac=beta*pa/(beta*pa+alpha*pb)
        pars=np.r_[frac,gamma]
    frac,gamma=pars
    t=(1-frac)*a+frac*b;t=(1-gamma)*t/peak(t)
    # place the independent offset outside any scattering order for the V and I statistics
    t[:,2,:,0]+=gamma
    return np.r_[pars,stats(t)],t
R['mixed']={}
for key,l,r in [('open','reference','wide'),('edges','wall','wall_wide'),('both','wall_size','wall_size_wide')]:
    a,b=H[l],H[r];ma,mb=a.mean(0),b.mean(0)
    v,fit=mixed(ma,mb)
    n=len(a)
    jack=np.array([mixed((ma*n-i)/(n-1),(mb*n-j)/(n-1))[0] for i,j in zip(a,b)])
    err=np.std(jack,axis=0)*np.sqrt(n-1)
    print(key,v,err)
    def prof(h):
        arr=h.sum(1)/peak(h)
        I=arr[:,:,0];V=arr[:,:,3];D=np.linalg.norm(arr[:,:,1:],axis=-1)/I
        return np.stack([I,(V-V[:,::-1])/2,D])
    def rms(q):
        return np.sqrt(np.mean((q[:,:,wing]-exp[:,:,wing])**2,axis=(1,2)))
    ii,ss,dd=[],[],[]
    for j in (1,3):
        I=P['int'+str(j)];s=np.interp(d,(np.arange(985)-495)*5/985,P['spin'+str(j)][::-1])
        ii.append(at(I));ss.append(at(I*s));dd.append(at(P['dop'+str(j)]))
    exp=np.stack([ii,(np.array(ss)-np.array(ss)[:,::-1])/2,dd])
    print('profile',rms(prof(ma)),rms(prof(fit)))
    R['mixed'][key]=dict(estimate=v.tolist(),se=err.tolist(),rmse_before=rms(prof(ma)).tolist(),rmse_after=rms(prof(fit)).tolist())
    if key=='edges':
        np.savez('graph4.npz',y=y,experiment=exp,baseline=prof(B.mean(0)),compound=prof(fit))
json.dump(R,open('v4.json','w'),indent=2)
# Spatial split. No fitting to V, degree of polarization or held-out I.
R['split']={}
for key,l,r in [('open','reference','wide'),('edges','wall','wall_wide'),('both','wall_size','wall_size_wide')]:
    x=H[l].mean(0);z=H[r].mean(0)
    xx=prof(x)[0];zz=prof(z)[0]
    rows=[]
    for train,test in [(wing&(abs(y)<1.75),abs(y)>1.75),(abs(y)>1.75,wing&(abs(y)<1.75))]:
        # exclude bins centred exactly on the boundary
        train=train & (abs(abs(y)-1.75)>1e-6);test=test & (abs(abs(y)-1.75)>1e-6)
        u,v,target=[q[:,train].mean(1) for q in (xx,zz,exp[0])]
        b,g=np.linalg.solve(np.array([v-u,1-u]).T,target-u)
        alpha=1-b-g
        f=b*peak(x)/(b*peak(x)+alpha*peak(z))
        vals,T=mixed(x,z,[f,g])
        def score(H):return np.sqrt(np.mean((prof(H)[:,:,test]-exp[:,:,test])**2,axis=(1,2)))
        rows.append([f,g,*score(x),*score(T)])
    R['split'][key]=np.array(rows).tolist()
    print(key,np.array(rows))
print('oblique',data.mean(),J[1::2])
json.dump(R,open('v4.json','w'),indent=2)
# Include odd wing intensity in the conversion of regional contrasts.
K=np.array([(at(P['int'+str(j)])[wing]*np.sign(y[wing])).mean() for j in range(1,5)])
even=(P['e1'][:,1]+P['e2'][:,1])/2
def harm(q): return A@[q[::2].mean(),(q[0]-q[2])/2,(q[1]-q[3])/2]
corr=even*harm(K)
vec=odd*harm(J)+corr
c=np.linalg.lstsq(A,vec,rcond=None)[0]
amp=np.linalg.norm(c[1:])
R['corrected_series']=[K.tolist(),float(abs(corr).max()),amp,100*np.mean((A@c-vec)**2)**.5/amp,100*(1-m/amp)]
print(R['corrected_series'])
for n in [1.33,1.5,1.]:
 print(n, np.degrees(np.arcsin(.05/n)),np.tan(np.arcsin(.05/n)))
np.savez('graph4.npz',y=y,experiment=exp,baseline=prof(B.mean(0)),compound=prof(mixed(B.mean(0),W.mean(0))[1]))
json.dump(R,open('v4.json','w'),indent=2)
