import sys; sys.path.insert(0,'.'); sys.path.insert(0,'tier0')
import argparse, numpy as np, soundfile as sf, stream as S
a=argparse.Namespace(base='models/quran-turbo.pt',ckpt='ckpt_ep2/optA-full/ckpts/checkpoint/ep2-end-step34722-wer0.86.ckpt',device='mps',dtype='fp16')
net=S.load_net(a)
s=S.Stream(net)
orig=s.validate
def v(sp,enc):
    w=s.win; words=w.words()
    t=(sp-w.start)/S.SR
    print(f"--- end {s.end/S.SR:.1f} spot t={t:.1f}s  ntoks {len(w.toks)} nwords {len(words)}  cands {s.candidates(sp)}")
    print(" est ends:",[round(w.born[i1-1]*0.3-0.2,1) for i0,i1 in words][:40])
    r=orig(sp,enc)
    if len(s.handovers)==1 and r:
        for j in s.candidates(sp):
            e=words[j][1]; pr=s.prompt_for(e); pre=([net.prev]+pr if pr else [])+net.sot_seq
            lg=net.logits(pre+w.toks[e:e+6],enc.out)
            pred=[int(lg[len(pre)-1+k].argmax()) for k in range(6)]
            print('  j',j,'prompt:',S.text_of(net,pr)[-40:],'| target:',S.text_of(net,w.toks[e:e+6]),'| pred:',S.text_of(net,pred))
    if r: print(" best",r[0],r[1])
    return r
s.validate=v
au,_=sf.read('tier0/out/t180.flac',dtype='float32')
for k in range(0,16000*90,1600):
    s.push(au[k:k+1600])
    if len(s.handovers)>=4: break
