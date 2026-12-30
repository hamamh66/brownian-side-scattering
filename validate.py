"""Compare orders 1 and 2 with an independent backward-ray calculation (470 nm, 2.4+0.1i)."""
from vector_mc import *
import time
t=time.time()
R=simulate(470,2.4+.1j,59000*1e3,w=2.0,box=(5.,6.,2.),foc=(-12.,0.,12.),ny=45,ylim=4.5,z0=.9,z1=1.1,nz=1,nb=60,nph=35_000_000)
print('mu_ext %.6f mu_sca %.6f per mm (reference 0.040601 0.030235)'%(R['mue'],R['mus']))
H=R['H'][:,:,:,0]; y=R['y']; S=stokes(H,0.)
ref={2:(.2237,-.0502,.1498),3:(.4969,-.0748,.0190),4:(.9260,-.0570,.0039)}
for Y in (2,3,4):
    i=np.argmin(abs(y-Y)); j=np.argmin(abs(y+Y)); i0=np.argmin(abs(y)); m=S.mean(0)[1]
    I=lambda o,q:m[o,q,0]; V=lambda o:(m[o,i,3]-m[o,j,3])/2
    f2=(I(1,i)+I(1,j))/(I(0,i)+I(0,j)+I(1,i)+I(1,j)); p2=V(1)/((I(1,i)+I(1,j))/2)
    rel=(I(0,i)+I(1,i))/(I(0,i0)+I(1,i0))
    b=S[:,1,1]; e=((b[:,i,3]-b[:,j,3])/(b[:,i,0]+b[:,j,0])).std()/np.sqrt(len(b))
    print('y=%d  f2 %.4f (ref %.4f)  V2/I2 %+.4f +- %.4f (ref %+.4f)  Irel %.4f (ref %.4f)'%(Y,f2,ref[Y][0],p2,e,ref[Y][1],rel,ref[Y][2]))
for f,F in enumerate((-12,0,12)):
    i=np.argmin(abs(y-2)); j=np.argmin(abs(y+2)); m=S.mean(0)[f,0]
    print('first order, y=2, focus %+d: V/I = %+.5f  (ref %+.5f)'%(F,(m[i,3]-m[j,3])/(m[i,0]+m[j,0]),(-.00463,0,.00461)[f]))
print('time %.0f s'%(time.time()-t))
