import cv2,numpy as np,glob  # furos por dentro da figura (bico aberto, marca d'água) são figura
for f in glob.glob("limpo/*-ave.png")+glob.glob("limpo/*-gente.png"):
    m=cv2.imread(f,0); b=(m>90).astype(np.uint8); c,_=cv2.findContours(b,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); c=[q for q in c if cv2.contourArea(q)>3000]; g=np.zeros_like(b); cv2.drawContours(g,c,-1,1,-1)
    d=cv2.erode(g,np.ones((9,9))); perto=cv2.dilate(g,np.ones((41,41))); m2=np.where(d>0,255,m)*perto; cv2.imwrite(f,m2.astype(np.uint8))
