import sys, argparse, numpy as np, soundfile as sf
sys.path.insert(0,'.'); sys.path.insert(0,'tier0')
import stream as S
a=argparse.Namespace(backend='cpp',ggml='models/ggml/ggml-quran-ep2-q5_1.bin')
net=S.load_net(a)
ages=[]; total=[0]; ev=[]; held={}
orig=S.Window.step
def step(self,lb,cap):
    before=list(zip(self.toks,self.born)); nb=self.enc.nblocks
    orig(self,lb,cap)
    k=0
    while k<min(len(before),len(self.toks)) and before[k][0]==self.toks[k]: k+=1
    for t,b in before[k:]: ages.append(nb-b)
    if k<len(before): ev.append(((nb-before[k][1]), len(before)-k))   # age and depth-from-tail of the first revised token
    # lag proxy: tokens held back as gray for each policy, sampled every step
    for A in (1,2,3,4):
        for D in (0,2,4):
            n=len(before)
            while n>0 and nb-before[n-1][1]<A: n-=1
            n=min(n,len(before)-D)
            held.setdefault((A,D),[]).append(len(before)-max(n,0))
    total[0]+=len(before)
S.Window.step=step
for f in sys.argv[1:]:
    au,_=sf.read(f,dtype='float32'); s=S.Stream(net,log=lambda m:None)
    for k in range(0,len(au),1600): s.push(au[k:k+1600])
    net.release(s.win.enc)
    if s.shadow: net.release(s.shadow.enc)
ages=np.array(ages)
print('revised token events',len(ages),'of',total[0],'token-steps')
for q in (50,90,99,99.9,100): print('age at revision  p%s = %.0f blocks'%(q,np.percentile(ages,q)))
for th in range(1,6): print('settle %d blocks (%.1fs): revisions that would hit committed text = %d (%.2f%%)'%(th,th*.3,(ages>=th).sum(),100*(ages>=th).mean()))

print('\npolicy: white = token age >= A blocks and not within last D tokens')
for A in (1,2,3,4):
    for D in (0,2,4):
        viol=sum(1 for age,depth in ev if age>=A and depth>D)
        print('A=%d (%.1fs) D=%d: committed-text revisions %2d / %d   mean gray tokens %.1f'%(A,A*.3,D,viol,len(ev),np.mean(held[(A,D)])))
