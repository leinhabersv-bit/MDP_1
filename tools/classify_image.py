"""Run the real configured model on a saved image; never sends hardware commands."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import vision

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('image');p.add_argument('--probe',type=int,default=None);p.add_argument('--original',action='store_true');a=p.parse_args()
    cfg=vision.get_config()
    if cfg['use_mock_model'] or cfg['use_mock_camera']:p.error('Mock model/camera not allowed for real-image classification')
    path=vision.abs_path('models/model_original.tflite' if a.original else cfg['model_path']);model=vision.TFLiteModel(path,vision.abs_path(cfg['labels_path']));img=vision.imread_any(a.image)
    if img is None:p.error('Unreadable image')
    label,conf,probs=model.predict(img);probe=vision.interpret_probe(a.probe);dest,reason=vision.decide(label,conf,probe)
    print(json.dumps(dict(label=label,confidence=conf,probabilities=probs,destination=dest,reason=reason,probe_status=probe,model=Path(path).name,hardware_command_sent=False),indent=2))
if __name__=='__main__':main()
