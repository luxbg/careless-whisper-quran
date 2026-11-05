import sys, time, argparse, numpy as np, soundfile as sf, torch
sys.path.insert(0,'.'); sys.path.insert(0,'tier0')
import stream as S
a=argparse.Namespace(base='models/quran-turbo.pt',ckpt='ckpt_ep2/optA-full/ckpts/checkpoint/ep2-end-step34722-wer0.86.ckpt',device='mps',dtype='fp16')
net=S.load_net(a)
au,_=sf.read('tier0/out/t180.flac',dtype='float32'); au=au[:16000*14]
s=S.Stream(net)
T={'enc':[], 'dec':[], 'nfwd':[]}
sync=torch.mps.synchronize
oe=S.EncState.feed
def fe(self,*x,**k):
    sync(); t=time.perf_counter(); r=oe(self,*x,**k); sync(); T['enc'].append((time.perf_counter()-t)*1000); return r
S.EncState.feed=fe
cnt=[0]
os_=S.Window.step
def st(self,*x,**k):
    sync(); cnt[0]=0; t=time.perf_counter(); r=os_(self,*x,**k); sync(); T['dec'].append((time.perf_counter()-t)*1000); T['nfwd'].append(cnt[0]); return r
S.Window.step=st
for k in range(0,len(au),1600): s.push(au[k:k+1600])
enc=[x for x in T['enc'] if x>1]; 
print('enc ms/chunk (calls with work): mean %.1f  last third %.1f'%(np.mean(enc),np.mean(enc[-len(enc)//3:])))
d=T['dec']; print('dec ms/step: mean %.1f last third %.1f ; fwd passes/step %.1f'%(np.mean(d),np.mean(d[-len(d)//3:]),np.mean(T['nfwd'])))
