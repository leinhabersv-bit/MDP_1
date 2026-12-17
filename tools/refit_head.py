"""Refit the original model's final classifier, using supplied training data only.
Run from project root: python tools/refit_head.py --data /path/to/database
Requires torch, scipy, scikit-learn and Pillow (audit environment only).
The original TFLite backbone is retained verbatim. The new linear logits are
represented exactly using paired ReLU units in the existing dense layers.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import confusion_matrix
from scipy.special import softmax
from scipy.optimize import minimize_scalar
from audit_tflite import Graph

LABELS=['Organic','Plastic','Paper','Metals','Other']
def samples(data,split):
    rows=[(p,i) for i,label in enumerate(LABELS) for p in sorted((Path(data)/split/label).iterdir()) if p.suffix.lower() in ('.jpg','.jpeg','.png','.webp')]
    if not rows: raise ValueError('Empty data')
    return rows

def image(path):
    return np.asarray(Image.open(path).convert('RGB').resize((224,224),Image.Resampling.BICUBIC),np.float32)/127.5-1

def infer(graph,rows,features=False):
    return np.concatenate([graph.predict(np.stack([image(p) for p,_ in rows[k:k+8]]),features=features) for k in range(0,len(rows),8)])

def refit(ft,yt):
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.01,max_iter=1000))
    # This is a training-only calibration estimate, not a new held-out test.
    o=cross_val_predict(model,ft,yt,cv=StratifiedKFold(5,shuffle=True,random_state=42),method='decision_function')
    result=minimize_scalar(lambda logt:-np.log(np.clip(softmax(o/np.exp(logt),axis=1)[np.arange(len(yt)),yt],1e-12,1)).mean(),bounds=(-2,2),method='bounded')
    T=float(np.exp(result.x));model.fit(ft,yt)
    scaler,head=model.steps[0][1],model.steps[1][1]
    w=head.coef_/scaler.scale_/T;b=(head.intercept_-((head.coef_/scaler.scale_)*scaler.mean_).sum(1))/T
    return model,T,w,b

def patch(graph,w,b,out):
    # Explicit shape and operation checks guard against using this patch on another graph.
    assert [(c,i,o) for c,i,o,_ in graph.ops[-3:]]==[(9,[177,39,1],178),(9,[178,40,-1],179),(25,[179],180)]
    assert graph.shapes[39]==[100,1280] and graph.shapes[1]==[100] and graph.shapes[40]==[5,100]
    assert graph.byte(graph.ops[-3][3],0)==1 and graph.byte(graph.ops[-2][3],0)==0
    W=np.zeros((100,1280),np.float32);B=np.zeros(100,np.float32);V=np.zeros((5,100),np.float32)
    for i in range(5):
        W[2*i]=w[i];W[2*i+1]=-w[i];B[2*i]=b[i];B[2*i+1]=-b[i];V[i,2*i]=1;V[i,2*i+1]=-1
    data=bytearray(graph.b);root=graph.u(0);sg=graph.vec(root,2)[0];ts=graph.vec(sg,0);buffers=graph.vec(root,4)
    for n,a in [(39,W),(1,B),(40,V)]:
        q=graph.ref(buffers[graph.num(ts[n],2)],0);raw=a.astype('<f4').tobytes();assert len(raw)==graph.u(q);data[q+4:q+4+len(raw)]=raw
    Path(out).write_bytes(data)

def metrics(p,y):
    pred=p.argmax(1);route=np.where((p.max(1)<.7)|(pred==4),4,pred);return {'top1_correct':int(sum(pred==y)),'total':len(y),'confusion_matrix':confusion_matrix(y,pred,labels=list(range(5))).tolist(),'routing_correct_at_0_70':int(sum(route==y)),'wrong_nonreject_bin':int(sum((route!=y)&(route!=4))),'unnecessary_reject':int(sum((route!=y)&(route==4)))}

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--original',default='models/model_original.tflite');p.add_argument('--out',default='models/model.tflite');p.add_argument('--report',default='docs/model_audit.json');a=p.parse_args();torch.set_num_threads(3)
    graph=Graph(a.original);train=samples(a.data,'Train');val=samples(a.data,'Val');yt=np.array([i for _,i in train]);y=np.array([i for _,i in val]);ft=infer(graph,train,True);fv=infer(graph,val,True);base=infer(graph,val);m,T,w,b=refit(ft,yt);patch(graph,w,b,a.out);candidate=infer(Graph(a.out),val);expected=softmax(m.decision_function(fv)/T,axis=1);delta=float(np.max(np.abs(candidate-expected)));assert delta<1e-4
    report={'runtime':'independent PyTorch float32 graph audit; official LiteRT execution still required','dataset':'supplied validation split reused for candidate comparison; not independent final test','labels':LABELS,'train_images':len(train),'temperature':T,'baseline':metrics(base,y),'candidate':metrics(candidate,y),'max_probability_delta_vs_fitted_head':delta,'original_sha256':hashlib.sha256(Path(a.original).read_bytes()).hexdigest(),'candidate_sha256':hashlib.sha256(Path(a.out).read_bytes()).hexdigest()};Path(a.report).write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
