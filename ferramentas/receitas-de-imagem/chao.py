import cv2,numpy as np  # continua a neve para baixo da foto, para a câmera poder abrir
for n in ("costas-vazio",):
    a=cv2.imread(f"imagens/{n}.png")[:1440].astype(np.float32); h,w=a.shape[:2]; e=420
    base=cv2.GaussianBlur(a[1395:1432].mean(0,keepdims=True),(0,0),60).repeat(e,0); r=np.random.default_rng(3); q=sum(cv2.resize(r.standard_normal((3*2**k,6*2**k)).astype(np.float32),(w,e),interpolation=2)/1.5**k for k in range(5)); base=base*(1-np.linspace(0,.18,e))[:,None,None]+(q/q.std()*5)[...,None]
    o=np.vstack([a,base]); m=np.clip((np.arange(h+e)-1385)/50,0,1)[:,None,None]; b2=np.vstack([a[:1440-e*0][-1:].repeat(0,0),o]); liso=o.copy(); liso[1385:1440]=base[:1]; o=o*(1-m)+liso*m; o[1440:]=base; cv2.imwrite(f"imagens/{n}.png",np.clip(o,0,255).astype(np.uint8))
