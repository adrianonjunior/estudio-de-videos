"""A parede: 25 vídeos de verdade passando juntos (5 x 5), cada um com a legenda tapada."""
import cv2,numpy as np,subprocess
B="yt/BHD_9YYmBlY.mp4"; D="baixado/drev.mp4"; U="baixado/dumugly.mp4"; Z="yt/30hZzd_0ymk.mp4"; R="yt/528jMWLBMw0.mp4"; E="yt/Ejh6qLDhwgs.mp4"; L="yt/waHQloyoNO8.mp4"
def dur(f): c=cv2.VideoCapture(f); return c.get(7)/c.get(5)
print({f:round(dur(f),1) for f in (B,D,U,Z,R,E,L)})
T=[(Z,1.5),(D,4.9),(R,3),(E,21),(B,2.9),(U,2.2),(Z,9),(B,8.6),(D,11.5),(R,9),(L,9.2),(B,11.7),(U,.0),(R,14),(E,26.4),(D,15.9),(Z,5.6),(B,25.4),(R,6.4),(D,0),(B,30),(E,62),(D,8.2),(Z,12.2),(B,17.6)]
N=84; W,H=216,384; Q=np.zeros((N,H*5,W*5,3),np.uint8)
for i,(f,t) in enumerate(T):
    c=cv2.VideoCapture(f); fps=c.get(5); d=c.get(7)/fps; c.set(0,t*1000); k=-1; q=None; n0=0
    for n in range(N):
        alvo=int(n*fps/24)
        while k<alvo:
            ok,x=c.read(); k+=1
            if ok: q=x
            else: break
        if q is None: print("vazio",f,t); break
        h,w=q.shape[:2]; lw=int(h*W/H); x0=(w-lw)//2+(int(.1*w) if f==E and t==21 else 0); a=q[:,max(0,x0):x0+lw]; Q[n,i//5*H:(i//5+1)*H,i%5*W:(i%5+1)*W]=cv2.resize(a,(W,H),interpolation=3)
p=subprocess.Popen("ffmpeg -v error -y -f rawvideo -pix_fmt bgr24 -s 1080x1920 -r 24 -i - -c:v libx264 -g 1 -crf 17 -pix_fmt yuv420p imagens/parede.mp4".split(),stdin=subprocess.PIPE); p.stdin.write(Q.tobytes()); p.stdin.close(); p.wait(); cv2.imwrite("par.jpg",np.hstack([Q[0],Q[40]]))
