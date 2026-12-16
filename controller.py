"""Single owner of serial state, cycle evidence, and asynchronous vision calls."""
import csv, json, math, queue, threading, time, uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from protocol import DESTINATIONS, parse

SCENARIOS = {'organic':('ORGANIC',.94,350),'plastic':('PLASTIC',.93,850),
 'paper':('PAPER',.91,880),'metal':('METAL',.96,220),'other':('OTHER',.92,780),
 'uncertain':('PLASTIC',.52,810),'camera':('NONE',0,700),'timeout':('PAPER',.91,880)}
FIELDS=['session','cycle_id','timestamp','mode','label','confidence','moisture_raw','probe_status','destination','status','reason','vision_ms','latency_s','error','expected_destination','actual_destination','jam','timeout','manual_intervention','image_path']

def stamp(): return datetime.now(timezone.utc).isoformat(timespec='seconds')

def simulated_classify(scenario, raw):
    # Exercise the supplied decision implementation.
    import vision
    label,conf,_=SCENARIOS[scenario]
    probe=vision.interpret_probe(raw)
    dest,reason=vision.decide(label,conf,probe)
    return dict(label=label,confidence=conf,destination=dest,reason='SIMULATED: '+reason,
                probe_status=probe,moisture_raw=raw,mock=True,ok=label!='NONE',vision_ms=0,image_path='')

def live_classify(raw):
    import vision
    return vision.classify(raw)

class Controller:
    def __init__(self, transport, mode, data_dir, classifier=None, vision_timeout=8, sort_timeout=5):
        self.transport=transport; self.mode=mode; self.data_dir=Path(data_dir); self.data_dir.mkdir(parents=True,exist_ok=True)
        self.session=uuid.uuid4().hex[:12]; self.state='CONNECTING'; self.error=''; self.current=None; self.rows=[]; self.seen=set()
        self.deadline=time.monotonic()+5; self.vision_timeout=vision_timeout; self.sort_timeout=sort_timeout
        self.classifier=classifier; self.future=None; self.pool=ThreadPoolExecutor(max_workers=1)
        self.commands=queue.Queue(); self.lock=threading.RLock(); self.stop_event=threading.Event(); self.thread=None
        self.log_path=self.data_dir/f'{mode.lower()}-{self.session}.csv'; self.events=[]
    def start(self):
        self.thread=threading.Thread(target=self.run,daemon=True); self.thread.start()
    def log_event(self,message):
        self.events.append({'time':stamp(),'message':message}); self.events=self.events[-30:]
    def send(self,line): self.transport.write(line); self.log_event('TX '+line)
    def persist(self):
        tmp=self.log_path.with_suffix('.tmp')
        with tmp.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=FIELDS,extrasaction='ignore'); w.writeheader(); w.writerows(self.rows)
        tmp.replace(self.log_path)
    def finish(self,status,error=''):
        if not self.current: return
        row=self.current; row['status']=status; row['error']=error
        row['latency_s']=round(time.monotonic()-row.pop('_start'),3)
        row['timeout']='Y' if 'TIMEOUT' in error else ''
        self.rows.append(row); self.current=None; self.persist()
    def fault(self,reason):
        self.state='FAULT'; self.error=reason; self.log_event(reason)
        try: self.send(f'STOP,{self.session}')
        except Exception: pass
        self.finish('FAILED',reason)
    def sync(self):
        self.state='CONNECTING'; self.error=''; self.deadline=time.monotonic()+5
        self.send(f'SYNC,{self.session}')
    def handle(self,line):
        p=parse(line); kind=p[0]; self.log_event('RX '+line)
        if kind=='BOOT':
            self.fault('BOARD_RESET: inspect tray and recover'); return
        if p[1]!=self.session: return
        if kind=='READY' and self.state=='CONNECTING': self.state='READY'; return
        if kind=='ERR':
            if self.state=='FAULT': return
            if self.state=='WAIT_CLEAR' or p[2]=='0' or (self.current and p[2]==self.current['cycle_id']): self.fault(p[3])
            return
        if kind=='CLEAR' and self.state=='WAIT_CLEAR': self.state='READY'; return
        if kind=='ITEM':
            if self.state!='READY' or p[2] in self.seen:
                self.fault('UNEXPECTED_ITEM'); return
            self.seen.add(p[2]); raw=int(p[3]); self.current={k:'' for k in FIELDS}
            self.current.update(session=self.session,cycle_id=p[2],timestamp=stamp(),mode=self.mode,moisture_raw=raw,status='INSPECTING',_start=time.monotonic())
            self.state='INSPECTING'; self.deadline=time.monotonic()+self.vision_timeout
            if self.classifier: self.future=self.pool.submit(self.classifier,raw)
            elif self.mode=='SIMULATION': self.future=self.pool.submit(simulated_classify,self.transport.scenario,raw)
            else: self.future=self.pool.submit(live_classify,raw)
            return
        if not self.current or p[2]!=self.current['cycle_id']: return
        if kind=='ACK' and self.state=='SORTING': self.log_event('Board accepted active command')
        elif kind=='DONE' and self.state=='SORTING':
            if p[3]!=self.current['destination']: self.fault('DESTINATION_MISMATCH'); return
            self.finish('COMMANDED'); self.state='WAIT_CLEAR'; self.deadline=time.monotonic()+20
    def advance(self):
        if self.state=='INSPECTING' and self.future.done():
            try: result=self.future.result()
            except Exception as e: result=dict(label='NONE',confidence=0,destination='REJECT',reason=f'Vision exception: {type(e).__name__}',ok=False,mock=False)
            self.future=None
            try:
                conf=float(result.get('confidence',0)); valid=math.isfinite(conf) and 0<=conf<=1
                if self.mode=='LIVE' and result.get('mock'): self.fault('MOCK_MODEL_BLOCKED'); return
                dest=result.get('destination')
                if not valid or dest not in DESTINATIONS or not result.get('ok',False): dest='REJECT'
                for k in ('label','probe_status','reason','vision_ms','image_path'): self.current[k]=result.get(k,'')
                self.current.update(confidence=conf if valid else 0,destination=dest,status='SORTING')
                self.send(f'SORT,{self.session},{self.current["cycle_id"]},{dest}')
                self.state='SORTING'; self.deadline=time.monotonic()+self.sort_timeout
            except Exception as e: self.fault('VISION_RESULT_INVALID')
        if self.state in ('CONNECTING','INSPECTING','SORTING','WAIT_CLEAR') and time.monotonic()>self.deadline:
            self.fault(self.state+'_TIMEOUT')
    def command(self, action, payload):
        with self.lock:
            if action=='inject':
                if self.mode!='SIMULATION' or self.state!='READY' or payload.get('scenario') not in SCENARIOS: raise ValueError('Simulation not ready or invalid scenario')
                self.transport.inject(payload['scenario'],SCENARIOS[payload['scenario']][2]); self.state='READY'
            elif action=='stop': self.fault('OPERATOR_STOP')
            elif action=='recover':
                if self.state!='FAULT' or (self.future and not self.future.done()): raise ValueError('Wait for vision to finish; recovery requires fault state')
                self.future=None; self.session=uuid.uuid4().hex[:12]; self.seen.clear(); self.sync()
            elif action=='verify':
                row=next((r for r in self.rows if r['session']==payload.get('session') and r['cycle_id']==payload.get('cycle_id')),None)
                if not row: raise ValueError('Unknown cycle')
                expected=payload.get('expected_destination'); actual=payload.get('actual_destination')
                if expected not in DESTINATIONS or actual not in (*DESTINATIONS,'NO_BIN'): raise ValueError('Invalid observation')
                row.update(expected_destination=expected,actual_destination=actual,jam='Y' if payload.get('jam') is True else '',manual_intervention='Y' if payload.get('manual_intervention') is True else '')
                self.persist()
            else: raise ValueError('Unknown action')
    def run(self):
        try:
            with self.lock: self.sync()
            while not self.stop_event.is_set():
                try:
                    line=self.transport.read()
                    with self.lock:
                        if line: self.handle(line)
                        self.advance()
                except Exception as e:
                    with self.lock: self.fault(f'LINK_OR_PROTOCOL_ERROR: {type(e).__name__}')
                    time.sleep(.15)
        finally:
            with self.lock:
                self.fault('CONTROLLER_SHUTDOWN'); self.transport.close()
            self.pool.shutdown(wait=False,cancel_futures=True)
    def snapshot(self):
        with self.lock:
            rows=[dict(r) for r in self.rows]; completed=[r for r in rows if r['status']=='COMMANDED']
            verified=[r for r in rows if r['expected_destination'] and r['actual_destination']]
            correct=[r for r in verified if r['expected_destination']==r['actual_destination'] and r['status']=='COMMANDED' and not any(r[k]=='Y' for k in ('jam','timeout','manual_intervention'))]
            times=[r['latency_s'] for r in rows]
            current={k:v for k,v in self.current.items() if k!='_start'} if self.current else None
            return dict(mode=self.mode,state=self.state,error=self.error,session=self.session,current=current,latest=current or (rows[-1] if rows else None),rows=rows[-100:],events=self.events[-12:],total=len(rows),completed=len(completed),failed=len(rows)-len(completed),counts={d:sum(r['destination']==d for r in completed) for d in DESTINATIONS},average=round(sum(times)/len(times),2) if times else None,maximum=max(times) if times else None,verified=len(verified),accuracy=round(100*len(correct)/len(verified),1) if verified and len(verified)==len(rows) and self.mode=='LIVE' else None,jams=sum(r['jam']=='Y' for r in rows))
    def close(self):
        self.stop_event.set()
        if self.thread: self.thread.join(2)
