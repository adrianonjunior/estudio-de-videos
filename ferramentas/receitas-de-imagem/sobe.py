import os,sys; os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[2]))
import cv2,numpy as np,torch,subprocess,time; import foto; from torch.nn import functional as F
r=foto._Amplia(); r.load_state_dict(torch.load(foto.M/"RealESRGAN_x4plus.pth",map_location="cpu",weights_only=True)["params_ema"]); r=r.eval().cuda().half()
def up(a,l=240,m=12):
    x=F.pad(torch.from_numpy(a.copy()).permute(2,0,1)[None].half().cuda()/255,(m,)*4,"reflect"); y=np.zeros((a.shape[0]*4,a.shape[1]*4,3),np.uint8)
    for i in range(0,a.shape[0],l):
        for j in range(0,a.shape[1],l):
            h,w=min(l,a.shape[0]-i),min(l,a.shape[1]-j)
            with torch.no_grad(): q=r(x[:,:,i:i+h+2*m,j:j+w+2*m])[0,:,m*4:(m+h)*4,m*4:(m+w)*4]
            y[i*4:(i+h)*4,j*4:(j+w)*4]=(q.float().clamp(0,1)*255).round().byte().permute(1,2,0).cpu().numpy()
    return y
for n in sys.argv[1:]:
    c=cv2.VideoCapture(f"imagens/{n}0.mp4"); t=time.time(); k=0
    p=subprocess.Popen(f"ffmpeg -v error -y -f rawvideo -pix_fmt bgr24 -s 1080x1920 -r 24 -i - -c:v libx264 -g 1 -crf 16 -pix_fmt yuv420p imagens/{n}.mp4".split(),stdin=subprocess.PIPE)
    while True:
        ok,a=c.read()
        if not ok: break
        p.stdin.write(cv2.resize(up(a[...,::-1])[...,::-1],(1080,1920),interpolation=cv2.INTER_AREA).tobytes()); k+=1
        if k==3: print(n,"s por quadro",round((time.time()-t)/3,2),flush=True)
    p.stdin.close(); p.wait(); print(n,k,"quadros",round(time.time()-t),"s",flush=True)
