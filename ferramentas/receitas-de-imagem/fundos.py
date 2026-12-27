import cv2,numpy as np,sys,os,shutil
D="imagens"; os.makedirs(D,exist_ok=True)
rng=np.random.default_rng(1)
def fundo(n):
    a=cv2.imread(f"limpo/{n}.png"); h,w=a.shape[:2]; m=np.zeros((h,w),np.uint8)
    for q in ("ave","gente"):
        if os.path.exists(f"limpo/{n}-{q}.png"): k=cv2.imread(f"limpo/{n}-{q}.png",0); m=np.maximum(m,k); cv2.imwrite(f"{D}/{n}-{q}.png",k)
    cv2.imwrite(f"{D}/{n}.png",a); M=cv2.dilate((m>12).astype(np.uint8),np.ones((27,27)))
    f=8; p=cv2.resize(a,(w//f,h//f),interpolation=3).astype(np.float32); pm=cv2.resize(M,(w//f,h//f),interpolation=0)>0; hh,ww=pm.shape
    # média das quatro direções, pesada pela distância: o céu continua céu e a neve continua neve, na altura certa
    S=np.zeros_like(p); P=np.zeros((hh,ww,1),np.float32)
    for y in range(hh):
        i=np.nonzero(~pm[y])[0]
        if len(i)==0: continue
        x=np.arange(ww); j=np.clip(np.searchsorted(i,x),0,len(i)-1); e=i[np.maximum(j-1,0)]; d=i[j]; de=np.where(e<=x,x-e+1.,1e4); dd=np.where(d>=x,d-x+1.,1e4)
        cor=lambda c:np.stack([p[y,np.clip(c+s,0,ww-1)] for s in (-1,0,1)]).mean(0)
        S[y]=(cor(e)/de[:,None]+cor(d)/dd[:,None])/(1/de+1/dd)[:,None]
    for _ in range(30):  # desfaz as listras de linha em linha
        b=cv2.GaussianBlur(S,(0,0),2.2,sigmaY=3.5); S=np.where(pm[...,None],b,p)
    g=cv2.resize(S,(w,h),interpolation=cv2.INTER_CUBIC)
    nuv=sum(cv2.resize(rng.standard_normal((4*2**k,5*2**k)).astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC)/1.6**k for k in range(6)); nuv/=nuv.std()
    g=g+nuv[...,None]*5; s=cv2.GaussianBlur(M.astype(np.float32),(0,0),7)[...,None]; s=np.where(m[...,None]>12,1,s)
    cv2.imwrite(f"{D}/{n}-fundo.png",np.clip(a*(1-s)+g*s,0,255).astype(np.uint8)); return cv2.resize(cv2.imread(f"{D}/{n}-fundo.png"),(540,480),interpolation=3)
I=[fundo(n) for n in "frente costas olha mar garra vento encosta boca branco".split()]
cv2.imwrite("fun.jpg",np.vstack([np.hstack(I[k:k+3]) for k in (0,3,6)]))
for n in ("ampla0.png","ampla0-ave.png","oco.png","perfil.png","olho.png"): shutil.copy("limpo/"+n,D)
shutil.copy("q30.png",D+"/ampla-perto.png"); np.savetxt(D+"/ampla-perto.txt",np.load("T30.npy"))
