import sys, time, argparse, numpy as np, soundfile as sf, torch
sys.path.insert(0,'.'); sys.path.insert(0,'tier0')
import stream as S, torch.nn.functional as F
a=argparse.Namespace(base='models/quran-turbo.pt',ckpt='ckpt_ep2/optA-full/ckpts/checkpoint/ep2-end-step34722-wer0.86.ckpt',device='mps',dtype='fp16')
net=S.load_net(a)
au,_=sf.read('tier0/out/t180.flac',dtype='float32'); au=au[:16000*12]
sync=torch.mps.synchronize
st=S.EncState(net)
T={'mel':[], 'conv':[], 'layers':[], 'cross':[]}
# warm
st.feed(lambda lo,hi: au[lo:hi], len(au), 10)
def t(): sync(); return time.perf_counter()
blocks=(len(au)-40)//4800
for k in range(st.mel_blocks, blocks):
    lo,hi=k*4800+40,(k+1)*4800+40
    a0=t(); mel=st.spec.calc_mel_with_new_frame(torch.from_numpy(au[lo:hi])).to(net.device,net.dtype); a1=t()
    e=net.enc; x=F.gelu(e.conv2(F.gelu(e.conv1(mel)))).permute(0,2,1); a2=t()
    # layers
    D=x.shape[-1]; x=x+e.positional_embedding[st.out.shape[0]:st.out.shape[0]+15].to(x.dtype)
    for i,f in enumerate(net.fe):
        nh=f["nh"]; sp=lambda tt: tt.view(1,tt.shape[1],nh,-1).transpose(1,2)
        h=F.layer_norm(x,(D,),*f["ln1"]); q,kv=F.linear(h,*f["qkv"]).split([D,2*D],-1)
        st.kv[i]=kv if st.kv[i] is None else torch.cat([st.kv[i],kv],1)
        kk,v=st.kv[i].split(D,-1)
        o=F.scaled_dot_product_attention(sp(q),sp(kk),sp(v)); x=x+F.linear(o.transpose(1,2).flatten(2),*f["o"])
        h=F.layer_norm(x,(D,),*f["ln2"]); x=x+F.linear(F.gelu(F.linear(h,*f["f1"])),*f["f2"])
    a3=t(); new=e.ln_post(x); st.out=torch.cat([st.out,new[0]],0)
    cross=F.linear(new,net.cross_w,net.cross_b); a4=t()
    T['mel'].append(a1-a0);T['conv'].append(a2-a1);T['layers'].append(a3-a2);T['cross'].append(a4-a3)
for k,v in T.items(): print(k,'%.1f ms'%(np.mean(v[3:])*1000))
# pure memory-bound floor: read all enc weights once
w=[p for p in net.enc.parameters()]; print('enc weight GB',sum(p.numel()*p.element_size() for p in w)/1e9)
