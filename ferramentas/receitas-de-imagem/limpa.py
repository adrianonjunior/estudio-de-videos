"""Junta ~10 quadros vizinhos do mesmo plano, alinhados, e fica com a mediana: some a poeira e o grão que o editor do vídeo pôs por cima."""
import cv2,numpy as np,sys
from concurrent.futures import ThreadPoolExecutor
def um(a):
    arq,t,nome,x0,x1,dt=a; c=cv2.VideoCapture(arq); f=c.get(5); n=int(t*f); I=[]
    c.set(1,max(0,n-int(dt*f)))
    for k in range(2*int(dt*f)+1):
        ok,q=c.read()
        if ok and k%max(1,int(dt*f/6))==0: I.append((abs(k-int(dt*f)),q[:,x0:x1]))
    I.sort(key=lambda z:z[0]); ref=I[0][1]; pq=lambda q:cv2.GaussianBlur(cv2.resize(cv2.cvtColor(q,6),None,fx=.25,fy=.25,interpolation=3),(0,0),1.2)
    out=[ref]; r0=pq(ref); cc=[]
    for _,q in I[1:]:
        M=np.eye(2,3,dtype=np.float32)
        try: s,M=cv2.findTransformECC(r0,pq(q),M,cv2.MOTION_AFFINE,(3,80,1e-5))
        except cv2.error: continue
        cc.append(round(s,3))
        if s<.985: continue
        M[:,2]*=4; out.append(cv2.warpAffine(q,M,(ref.shape[1],ref.shape[0]),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT))
    m=np.median(np.stack(out),0).astype(np.uint8); cv2.imwrite(f"limpo/{nome}.png",m); return nome,m.shape,len(out),cc[:4]
B="yt/BHD_9YYmBlY.mp4"; X0,X1=470,2090
L=[(B,13.2,"encosta",357,2200,.12),(B,27,"frente",447,2110,.3),(B,29,"vento",452,2116,.2),(B,16,"costas",470,2090,.3),(B,17.9,"olha",555,2010,.2),(B,12.6,"mar",470,2090,.2),(B,5.8,"oco",470,2090,.15),(B,30.6,"branco",452,2116,.3),(B,0.8,"olho",470,2090,.3),(B,3.2,"garra",470,2090,.2),(B,14.8,"perfil",357,2200,.12),(B,23.5,"boca",555,2010,.15)]
with ThreadPoolExecutor(4) as p:
    for r in p.map(um,L): print(*r)
