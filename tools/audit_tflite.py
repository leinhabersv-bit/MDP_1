"""Independent PyTorch execution of the supplied FLOAT32 graph for offline audit.
Not a general TFLite runtime, not used for hardware operation.
Supports only the seven operators in this exact graph, fails on unsupported variants.
"""
import struct, hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

class Graph:
    def __init__(self,path):
        self.b=Path(path).read_bytes(); b=self.b
        assert b[4:8]==b'TFL3'
        self.u=lambda p:struct.unpack_from('<I',b,p)[0]
        self.i=lambda p:struct.unpack_from('<i',b,p)[0]
        self.h=lambda p:struct.unpack_from('<H',b,p)[0]
        root=self.u(0); codes=self.vec(root,1); sg,=self.vec(root,2)
        ts=self.vec(sg,0); bufs=self.vec(root,4); self.shapes=[self.vec(t,0,False) for t in ts]; self.constants={}; self.ops=[]
        self.input,=self.vec(sg,1,False);self.output,=self.vec(sg,2,False)
        for n,t in enumerate(ts):
            typ=self.byte(t,1); assert typ in (0,2)
            buf=bufs[self.num(t,2)]; p=self.ref(buf,0)
            if p and self.u(p):
                ar=np.frombuffer(b[p+4:p+4+self.u(p)],dtype='<f4' if typ==0 else '<i4').copy().reshape(self.shapes[n]);self.constants[n]=torch.from_numpy(ar)
        for op in self.vec(sg,3):
            code=self.num(codes[self.num(op,0)],3); ins=self.vec(op,1,False);out,=self.vec(op,2,False); opt=self.ref(op,4); assert code in (0,3,4,9,25,34,40)
            self.ops.append((code,ins,out,opt))
    def field(self,p,n):
        if not p:return 0
        v=p-self.i(p);return p+self.h(v+4+n*2) if 4+n*2<self.h(v) and self.h(v+4+n*2) else 0
    def ref(self,p,n):
        q=self.field(p,n);return q+self.u(q) if q else 0
    def vec(self,p,n,refs=True):
        q=self.ref(p,n);return [(k+self.u(k) if refs else self.i(k)) for k in range(q+4,q+4+self.u(q)*4,4)] if q else []
    def num(self,p,n,d=0):
        q=self.field(p,n);return self.i(q) if q else d
    def byte(self,p,n,d=0):
        q=self.field(p,n);return self.b[q] if q else d
    @staticmethod
    def activation(x,a):
        if a==0:return x
        if a==1:return x.relu()
        if a==3:return x.clamp(0,6)
        raise ValueError(f'Unsupported activation {a}')
    @torch.inference_mode()
    def predict(self,batch,features=False):
        # Internal activations use NCHW; constants retain FlatBuffer layout.
        v=dict(self.constants);v[self.input]=torch.as_tensor(batch).permute(0,3,1,2).contiguous()
        for code,ins,out,opt in self.ops:
            x=v[ins[0]]
            if code==34:
                p=v[ins[1]].tolist();assert p[0]==[0,0] and p[3]==[0,0];y=F.pad(x,(*p[2],*p[1]))
            elif code in (3,4):
                w=v[ins[1]];bias=v[ins[2]];stride=(self.num(opt,2,1),self.num(opt,1,1)); padding=self.byte(opt,0); a=self.byte(opt,3 if code==3 else 4)
                if code==3:w=w.permute(0,3,1,2).contiguous();groups=1;assert self.num(opt,4,1)==1 and self.num(opt,5,1)==1
                else:w=w.permute(3,0,1,2).contiguous();groups=x.shape[1];assert self.num(opt,3,1)==1 and self.num(opt,5,1)==1 and self.num(opt,6,1)==1
                if padding==0:
                    oh,ow=self.shapes[out][1:3];ph=max(0,(oh-1)*stride[0]+w.shape[2]-x.shape[2]);pw=max(0,(ow-1)*stride[1]+w.shape[3]-x.shape[3]);x=F.pad(x,(pw//2,pw-pw//2,ph//2,ph-ph//2))
                elif padding!=1:raise ValueError('Unknown padding')
                y=self.activation(F.conv2d(x,w,bias,stride,groups=groups),a)
            elif code==0:y=self.activation(x+v[ins[1]],self.byte(opt,0))
            elif code==40:
                assert v[ins[1]].tolist()==[1,2];y=x.mean((2,3))
                if features:return y.numpy()
            elif code==9:y=self.activation(F.linear(x,v[ins[1]],v[ins[2]] if len(ins)>2 and ins[2]>=0 else None),self.byte(opt,0))
            elif code==25:
                q=self.field(opt,0);beta=struct.unpack_from('<f',self.b,q)[0] if q else 1.;y=(x*beta).softmax(-1)
            v[out]=y
        return v[self.output].numpy()
