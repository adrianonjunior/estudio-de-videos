import cv2,numpy as np
o=cv2.imread("imagens/costas-vazio.png").astype(np.float32); h,w=o.shape[:2]
m=np.maximum(cv2.imread("limpo/costas-ave.png",0),cv2.imread("limpo/costas-gente.png",0)); m=cv2.GaussianBlur(cv2.dilate((m>10).astype(np.uint8),np.ones((61,61))).astype(np.float32),(0,0),25)
y=np.arange(h)[:,None]; ceu=np.clip((1010-y)/120,0,1)*m; lo=cv2.GaussianBlur(o,(0,0),9); liso=cv2.GaussianBlur(o,(0,0),42)
cv2.imwrite("imagens/costas-vazio.png",np.clip(o+(liso-lo)*ceu[...,None],0,255).astype(np.uint8))
