"""Exercise actual model weights -> Vision API -> Core -> simulated Arduino.
Audit only: official LiteRT remains mandatory for hardware. No physical test.
Run: python tools/audit_pipeline.py --data /path/to/database
"""
import argparse, json, tempfile, time, sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import vision
from controller import Controller
from transport import SimTransport
from audit_tflite import Graph
from refit_head import samples, metrics

class AuditInterpreter:
    def __init__(self, model_path):self.graph=Graph(model_path);self.x=None
    def allocate_tensors(self):pass
    def get_input_details(self):return [{'shape':np.array([1,224,224,3]),'dtype':np.float32,'quantization':(0.,0),'index':0}]
    def get_output_details(self):return [{'shape':np.array([1,5]),'dtype':np.float32,'quantization':(0.,0),'index':180}]
    def set_tensor(self,index,x):assert index==0;self.x=x
    def invoke(self):self.y=self.graph.predict(self.x)
    def get_tensor(self,index):assert index==180;return self.y

def wait(c,check,seconds=12):
    until=time.monotonic()+seconds
    while time.monotonic()<until:
        s=c.snapshot()
        if check(s):return s
        time.sleep(.02)
    raise AssertionError(c.snapshot())

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--report',default='docs/pipeline_audit.json');a=p.parse_args();torch.set_num_threads(3)
    rows=samples(a.data,'Val');labels=vision.VALID_LABELS;results=[];probs=[];selected={}
    with patch.object(vision,'_interpreter_class',return_value=AuditInterpreter), patch.object(vision,'_save_and_log'):
        vision._model=None;model=vision.get_model();assert model.labels==labels
        for path,expected in rows:
            image=vision.imread_any(str(path));assert image is not None
            with patch.object(vision,'capture_stable_image',return_value=image):r=vision.classify(850)
            assert r['ok'] and not r['mock'],r
            probs.append([r['probabilities'][label] for label in labels]);results.append(r)
            destination=vision.LABEL_TO_DESTINATION.get(labels[expected],'REJECT')
            if r['destination']==destination and expected not in selected:selected[expected]=(image,r)
        assert len(selected)==5
        with tempfile.TemporaryDirectory() as temp:
            t=SimTransport();current=[None];c=Controller(t,'SIMULATION',temp,classifier=lambda raw:vision.classify(raw));c.start();cycle_results=[]
            try:
                wait(c,lambda s:s['state']=='READY')
                for i in range(5):
                    image,r=selected[i];before=c.snapshot()['total'];current[0]=image
                    with patch.object(vision,'capture_stable_image',return_value=image):
                        c.command('inject',{'scenario':'plastic'});s=wait(c,lambda s:s['total']>before and s['state']=='READY');row=s['rows'][-1]
                    assert row['destination']==r['destination'] and row['label']==r['label'] and row['status']=='COMMANDED',row
                    assert s['accuracy'] is None
                    cycle_results.append({'expected':vision.LABEL_TO_DESTINATION.get(labels[i],'REJECT'),'command':row['destination'],'status':row['status']})
                # Real recognition failure goes to REJECT, never a material bin.
                before=c.snapshot()['total']
                with patch.object(vision,'capture_stable_image',side_effect=vision.VisionError('AUDIT_CAMERA_FAILURE')):
                    c.command('inject',{'scenario':'camera'});s=wait(c,lambda s:s['total']>before and s['state']=='READY')
                assert s['rows'][-1]['destination']=='REJECT' and s['rows'][-1]['status']=='COMMANDED'
                assert 'AUDIT_CAMERA_FAILURE' in s['rows'][-1]['reason'];assert s['accuracy'] is None
                assert c.log_path.exists()
            finally:c.close()
    report={'scope':'actual candidate weights, independent graph execution, production vision.py preprocessing/decision API, simulated board only','all_images_vision_api':metrics(np.asarray(probs),np.array([i for _,i in rows])),'representative_pipeline_cycles':cycle_results,'camera_failure_reject':'PASS','simulation_accuracy_hidden':'PASS','csv_persistence':'PASS'}
    Path(a.report).write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
