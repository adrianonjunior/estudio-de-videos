import cv2,numpy as np
I="roteiros/opium-bird/imagens/"; r=lambda n:cv2.imdecode(np.fromfile(I+n+".png",np.uint8),1); w=lambda n,x:cv2.imencode(".png",x)[1].tofile(I+n+".png")
for n,(x,y,k) in {"branco":(748,440,1),"branco-rosto":((748-545)*4,(440-40)*4,4)}.items():
    a=r(n); m=np.zeros(a.shape[:2],np.uint8); cv2.ellipse(m,(x,y),(15*k,19*k),0,0,360,255,-1); b=cv2.inpaint(a,m,5*k,cv2.INPAINT_TELEA); s=cv2.GaussianBlur(m,(0,0),3*k)[...,None]/255.; g=b+cv2.GaussianBlur(np.random.default_rng(1).normal(0,2,a.shape),(0,0),k); w(n,np.clip(a*(1-s)+g*s,0,255).astype(np.uint8))
for n in ("encosta","encosta-fundo"):
    a=r(n).astype(np.float32); m=np.zeros(a.shape[:2],np.float32); cv2.fillPoly(m,[np.int32([(980,0),(1260,0),(1290,300),(1420,470),(1330,480),(1180,440),(1060,370),(1000,150)])],1.); m=cv2.GaussianBlur(m,(0,0),28)[...,None]
    w(n,np.clip(a*(1-m)+cv2.GaussianBlur(a,(0,0),38)*m,0,255).astype(np.uint8))
