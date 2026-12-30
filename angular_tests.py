"""Averaging error in the paired magnetite maps, and angular law of the 19-angle gold series."""
import json,numpy as np
Z=np.load('paired_rows.npz'); P=np.load('published_profiles.npz'); N=json.load(open('numbers.json')); R={'maps':[]}
w0=None
for c,(I,s,V,dI,ds) in zip(Z['conc'],Z['rows']):
    n=len(I); g=np.convolve(I,np.ones(9)/9,'same'); q=np.where(g>g.min()+(g.max()-g.min())/2)[0]; mid=(q[0]+q[-1])/2
    w0=w0 or (q[-1]-q[0])/np.sqrt(2*np.log(2)); d=(mid-np.arange(n))/w0; h=min(d.max(),-d.min()); row=dict(conc=float(c))
    for lo in (1.5,1.75,1.25):
        W=lambda f:((f[(d>lo)&(d<h)]).mean()-(f[(d<-lo)&(d>-h)]).mean())/2
        J=(I[(d>lo)&(d<h)].mean()+I[(d<-lo)&(d>-h)].mean())/2; cov=W(V)-W(I*s)
        row[str(lo)]=dict(V=float(W(V)),product=float(W(I*s)),rel=float(cov/W(V)),over_J=float(cov/J))
    R['maps'].append(row); print('%.2f'%c,*['%s: %+.1f%% %+.4f'%(k,100*v['rel'],v['over_J']) for k,v in row.items() if k!='conc'])
t=P['e1'][:,0]; odd=(P['e1'][:,1]-P['e2'][:,1])/2; J={a:N[f'wing_I_{a}'][1] for a in (0,45,90,135)}
A=np.c_[np.ones_like(t),np.cos(2*t),np.sin(2*t)]; B=np.c_[A,np.cos(4*t),np.sin(4*t)]
I0,Ic,Is=(J[0]+J[90])/2,(J[0]-J[90])/2,(J[45]-J[135])/2
def fit(q):
    c=np.linalg.lstsq(A,q,rcond=None)[0]; e=q-A@c; return c,np.sqrt(np.diag(np.linalg.inv(A.T@A))*(e@e)/(len(t)-3)),np.sqrt(np.mean(e**2)),np.linalg.lstsq(B,q,rcond=None)[0][3:]
q=odd*(I0+Ic*np.cos(2*t)+Is*np.sin(2*t)); c,se,rms,c4=fit(q)
R['series']=dict(coef=c.tolist(),se=se.tolist(),rms=float(rms),fourth=c4.tolist(),fourth_contrast=fit(odd)[3].tolist(),rms_contrast=float(fit(odd)[2]),
  rotation_deg=float(np.degrees(np.arctan2(c[2],c[1]))/2),model=[(N['wing_V_0'][0]+N['wing_V_90'][0])/2,(N['wing_V_0'][0]-N['wing_V_90'][0])/2,0.],
  at={a:float(c@[1,np.cos(2*np.radians(a)),np.sin(2*np.radians(a))]) for a in (0,45,90,135)},psi=t.tolist(),signal=q.tolist(),
  oblique_norm=fit(q*(J[45]+J[135])/(J[0]+J[90]))[0].tolist(),peaks=dict(axial=(N['peaks_dat']['0']+1)/2,oblique=(N['peaks_dat']['45']+N['peaks_dat']['135'])/2,unpolarized=float(P['int5'].max()/P['int3'].max())))
m=np.array(R['series']['model']); R['series']['rms_model']=float(np.sqrt(np.mean((A@m-q)**2)))
print({k:v for k,v in R['series'].items() if k not in('psi','signal')}); json.dump(R,open('angular_tests.json','w'),indent=1)
