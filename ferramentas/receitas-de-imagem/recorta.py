"""recorta.py nomes... : separa cada figura (ave, pessoa) das imagens limpas. SAM2 na CPU, porque a placa está com a voz."""
import sys,os; os.environ["CUDA_VISIBLE_DEVICES"]=""; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[2]))
import cv2,numpy as np,torch; torch.set_num_threads(4); from foto import recortar
P=dict(
 frente=dict(ave=([(766,200),(802,720),(861,1238),(1010,950)],[(445,864),(300,300)]),gente=([(445,620),(445,950),(430,1390),(282,920)],[(802,720),(200,500)])),
 costas=dict(ave=([(931,173),(1012,720),(998,1267),(1150,1150)],[(443,820),(1400,600)]),gente=([(443,820),(434,1065),(440,1377)],[(800,900),(300,700)])),
 olha=dict(ave=([(623,200),(494,662),(442,1267),(700,700)],[(1117,893),(900,300)]),gente=([(1117,893),(1130,1152),(1130,1400)],[(900,900),(1300,700)])),
 mar=dict(ave=([(868,173),(868,518),(810,950),(1020,900)],[(300,300),(1400,900)])),
 branco=dict(ave=([(757,173),(802,720),(802,1267),(1010,518),(640,480),(540,900),(620,1200)],[(104,1094),(300,300)]),gente=([(104,1094),(110,1300)],[(300,1200)])),
 garra=dict(ave=([(723,288),(723,864),(1287,950),(289,1267),(730,130)],[(200,400),(1400,400)])),
 vento=dict(ave=([(772,230),(772,634),(951,1267)],[(386,662),(1400,500)]),gente=([(386,662),(386,1094)],[(772,634),(150,600)])),
 encosta=dict(ave=([(981,691),(971,950),(971,590)],[(500,500),(1200,1200)])),
 boca=dict(ave=([(740,160),(740,560),(640,1150),(960,1150)],[(300,300),(1300,900)]),gente=([(885,640),(885,950),(870,1200)],[(700,700)])))
for n in sys.argv[1:]:
    a=cv2.imread(f"limpo/{n}.png")[...,::-1].copy(); g=a.astype(np.float32).mean(2)/255
    for q,(d,f) in P[n].items():
        x=[p[0] for p in d]; y=[p[1] for p in d]
        m=recortar(a,[list(map(float,p)) for p in d],[list(map(float,p)) for p in f]).astype(np.float32)
        b=lambda z,r=10:cv2.boxFilter(z,-1,(2*r+1,2*r+1)); I,M=b(g),b(m); A=(b(g*m)-I*M)/(b(g*g)-I*I+2e-4); m2=b(A)*g+b(M-A*I)  # filtro guiado: a borda segue as penas
        m=np.where((m>.98)&(cv2.erode((m>.5).astype(np.uint8),np.ones((25,25)))>0),1,np.clip((m2-.12)/.7,0,1)); cv2.imwrite(f"limpo/{n}-{q}.png",(m*255).astype(np.uint8)); print(n,q,round(float(m.mean()),3),flush=True)
