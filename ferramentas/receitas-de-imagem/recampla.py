import os,sys; os.chdir(os.path.dirname(os.path.abspath(__file__))); os.environ["CUDA_VISIBLE_DEVICES"]=""; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[2]))
import cv2,numpy as np,torch; torch.set_num_threads(6); from foto import recortar
a=cv2.imread("limpo/ampla0.png")[...,::-1].copy(); h,w=a.shape[:2]; k=w/450; P=lambda x,y:[x*k,y*k*1.0]
q=a[int(330*k):int(520*k),int(160*k):int(300*k)].copy(); z=4; q=cv2.resize(q,None,fx=z,fy=z,interpolation=2); o=lambda x,y:[(x-65-160)*k*z,(y-330)*k*z]
m=recortar(q,[o(285,360),o(280,430),o(270,480),o(313,390),o(315,440),o(318,490)],[o(240,400),o(345,400),o(290,515)]); M=np.zeros((h,w),np.float32); m=cv2.resize(m.astype(np.float32),(int(300*k)-int(160*k),int(520*k)-int(330*k)),interpolation=3); M[int(330*k):int(520*k),int(160*k):int(300*k)]=m; cv2.imwrite("limpo/ampla0-ave.png",(np.clip(M,0,1)*255).astype(np.uint8)); print(M.mean())
v=(a*(.3+.7*M[...,None])).astype(np.uint8)[...,::-1]; cv2.imwrite("ampla.jpg",np.hstack([a[...,::-1],v]))
