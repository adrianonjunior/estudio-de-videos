import cv2,numpy as np
I="roteiros/opium-bird/imagens/"; r=lambda n:cv2.imdecode(np.fromfile(I+n+".png",np.uint8),1); w=lambda n,x:cv2.imencode(".png",x)[1].tofile(I+n+".png")
for n,(x,y,k) in {"branco":(753,441,1),"branco-rosto":((753-545)*4,(441-40)*4,4)}.items():
    a=r(n); m=np.zeros(a.shape[:2],np.uint8); cv2.ellipse(m,(x,y),(21*k,21*k),0,0,360,255,-1); b=cv2.inpaint(a,m,5*k,cv2.INPAINT_TELEA); s=cv2.GaussianBlur(m,(0,0),3*k)[...,None]/255.; g=b+cv2.GaussianBlur(np.random.default_rng(1).normal(0,2,a.shape),(0,0),k); w(n,np.clip(a*(1-s)+g*s,0,255).astype(np.uint8))

a=r("branco-rosto"); b=r("branco"); z=a[1400:1839,600:1040]; y=cv2.resize(b[375:500,685:810],(440,439),interpolation=1); cv2.imwrite("z.png",np.hstack([z,y]))