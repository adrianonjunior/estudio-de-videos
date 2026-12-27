import cv2,numpy as np  # o quadro de perto com a luz do quadro aberto, para o encaixe não aparecer
b=cv2.imread("limpo/ampla0.png"); q=cv2.imread("q30.png"); T=np.load("T30.npy"); h,w=q.shape[:2]
u=cv2.warpPerspective(b,T,(w,h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT).astype(np.float32); q=q.astype(np.float32); s=70
g=lambda z:cv2.GaussianBlur(z,(0,0),s); o=np.clip(q-g(q)+g(u),0,255).astype(np.uint8); cv2.imwrite("imagens/ampla-perto.png",o); cv2.imwrite("perto.jpg",np.hstack([u,o])); print(np.linalg.inv(T)@np.array([[0,w],[0,h],[1,1.]]))
