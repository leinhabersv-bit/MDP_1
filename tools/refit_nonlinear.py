"""Train augmented nonlinear classifier and export candidate. Run from project root with --data path/to/database. Audit independently before promotion."""
import sys,os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import numpy as np,torch,json,argparse
from PIL import Image
from sklearn.model_selection import StratifiedKFold
from scipy.special import softmax
from scipy.optimize import minimize_scalar
from pathlib import Path
sys.path.insert(0,'tools');from refit_head import Graph,metrics,samples
parser=argparse.ArgumentParser();parser.add_argument('--data',required=True);parser.add_argument('--output',default='models/model_mlp_candidate.tflite');parser.add_argument('--report',default='docs/model_v3_training.json');args=parser.parse_args()
torch.set_num_threads(2);g=Graph('models/model_original.tflite');train=samples(args.data,'Train');val=samples(args.data,'Val');yt=np.array([i for _,i in train]);y=np.array([i for _,i in val])
def view(p,kind):
 im=Image.open(p).convert('RGB');w,h=im.size
 if kind=='crop':
  size=min(w,h);im=im.crop(((w-size)//2,(h-size)//2,(w+size)//2,(h+size)//2))
 a=np.asarray(im.resize((224,224),Image.Resampling.BICUBIC),np.float32)/127.5-1
 return a[:,::-1].copy() if kind=='flip' else a
def features(rows,kind):
 return np.concatenate([g.predict(np.stack([view(p,kind) for p,_ in rows[i:i+8]]),features=True) for i in range(0,len(rows),8)])
ft=features(train,'original');fv=features(val,'original');ff=features(val,'flip');views=[ft,features(train,'flip'),features(train,'crop')];folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(ft,yt))

def fit(tr,te,kind,wd,epochs):
 torch.manual_seed(42);x=np.concatenate([v[tr] for v in views[:kind]]);t=np.tile(yt[tr],kind);mu=x.mean(0);sd=np.maximum(x.std(0),.1);X=torch.tensor((x-mu)/sd);Y=torch.tensor(t);m=torch.nn.Sequential(torch.nn.Linear(1280,99),torch.nn.ReLU(),torch.nn.Dropout(.2),torch.nn.Linear(99,5));opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=wd)
 for epoch in range(epochs):
  m.train()
  for idx in torch.randperm(len(Y)).split(64):
   opt.zero_grad();loss=torch.nn.functional.cross_entropy(m(X[idx]),Y[idx]);loss.backward();opt.step()
 m.eval()
 with torch.no_grad():q=m(torch.tensor((te-mu)/sd)).numpy()
 return q,m,mu,sd
choices=[]
for kind in [2,3]:
 for wd in [.03,.2]:
  for epochs in [12,25]:
   o=np.zeros((len(yt),5));
   for tr,te in folds:o[te]=fit(tr,ft[te],kind,wd,epochs)[0]
   score=(o.argmax(1)==yt).mean();choices.append((score,kind,wd,epochs,o));print(score,kind,wd,epochs,flush=True)
score,kind,wd,epochs,o=max(choices,key=lambda z:z[0]);T=float(np.exp(minimize_scalar(lambda t:-np.log(np.clip(softmax(o/np.exp(t),axis=1)[np.arange(len(yt)),yt],1e-12,1)).mean(),bounds=(-2,2),method='bounded').x));q,m,mu,sd=fit(np.arange(len(yt)),fv,kind,wd,epochs);p=softmax(q/T,axis=1);qf=softmax(fit(np.arange(len(yt)),ff,kind,wd,epochs)[0]/T,axis=1);print('selected',score,kind,wd,epochs,'single',metrics(p,y),'flip',metrics((p+qf)/2,y),flush=True)
# export exact model with bias represented as 100th constant unit
W=np.zeros((100,1280),np.float32);B=np.ones(100,np.float32);V=np.zeros((5,100),np.float32);W[:99]=m[0].weight.detach().numpy()/sd;B[:99]=m[0].bias.detach().numpy()-W[:99]@mu;V[:,:99]=m[3].weight.detach().numpy()/T;V[:,99]=m[3].bias.detach().numpy()/T
g=Graph('models/model_original.tflite');data=bytearray(g.b);root=g.u(0);sg=g.vec(root,2)[0];ts=g.vec(sg,0);buffers=g.vec(root,4)
for n,arr in [(39,W),(1,B),(40,V)]:
 pos=g.ref(buffers[g.num(ts[n],2)],0);raw=arr.astype('<f4').tobytes();assert len(raw)==g.u(pos);data[pos+4:pos+4+len(raw)]=raw
Path(args.output).write_bytes(data);Path(args.report).write_text(json.dumps({'train_cv_accuracy':score,'kind':kind,'weight_decay':wd,'epochs':epochs,'temperature':T,'single':metrics(p,y),'flip':metrics((p+qf)/2,y)},indent=2))
