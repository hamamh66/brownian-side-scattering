import numpy as np
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
d=np.load('graph4.npz')
c=Canvas('../Figures/Fig7_wings.pdf',pagesize=(500,357))
colors=['#182d40','#b44b18','#007873']
def label(x,y,t,size=9,bold=False,align='left'):
    c.setFillColor(HexColor(colors[0]));c.setFont('Helvetica-Bold' if bold else 'Helvetica',size)
    {'left':c.drawString,'right':c.drawRightString,'center':c.drawCentredString}[align](x,y,t)
def line(x,y,X,Y,color,w=1):
    c.setStrokeColor(HexColor(color));c.setLineWidth(w);c.line(x,y,X,Y)
for i,t in enumerate(['Published profiles','Reference','Halo + background']):
    x=[48,217,343][i];line(x,344,x+20,344,colors[i],1.6);label(x+25,341,t)
for j in range(2):
 x=49+246*j;label(x+95,320,'Input  '+['0°','90°'][j],10,True,'center')
 for r in range(3):
    y=229-r*99
    arr=[]
    for key in ['experiment','baseline','compound']:
        f=d[key][r,j]
        arr.append((f[35:]+(-1 if r==1 else 1)*f[::-1][35:])/2*(1000 if r!=2 else 1))
    lo,hi=[(0,80),((0,12) if not j else (-12,0)),(0,1)][r]
    if r==0:hi=100
    if min(map(min,arr))<lo or max(map(max,arr))>hi: print('limits',j,r,min(map(min,arr)),max(map(max,arr)))
    X=lambda a:x+194*(a-1)/1.5
    Y=lambda a:y+68*(a-lo)/(hi-lo)
    for a in [lo,(lo+hi)/2,hi]:
        line(x,Y(a),x+194,Y(a),'#cfdbdd',.55);label(x-5,Y(a)-3,'%g'%a,8,False,'right')
    for a in [1,1.5,2,2.5]:
        line(X(a),y,X(a),y+68,'#dfebed',.4)
        if r==2:label(X(a),y-12,'%g'%a,8,False,'center')
    label(x,y+74,['Intensity  (× 1000)','Odd circular signal  (× 1000)','Degree of polarization'][r],9,True)
    for i,vals in enumerate(arr):
        c.setDash([4,2] if i==1 else [])
        path=c.beginPath()
        for l,(a,v) in enumerate(zip(d['y'][35:],vals)):
            (path.lineTo if l else path.moveTo)(X(a),Y(v))
        c.setStrokeColor(HexColor(colors[i]));c.setLineWidth([1,1.35,1.5][i]);c.drawPath(path);c.setDash([])
        if i==0:
            c.setFillColor(HexColor(colors[i]))
            for a,v in zip(d['y'][35:],vals):c.circle(X(a),Y(v),1.4,fill=1,stroke=0)
 label(x+95,5,'Distance from beam axis (mm)',9,False,'center')
c.save()
