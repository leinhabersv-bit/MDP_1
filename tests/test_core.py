import sys,time,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from controller import Controller
from transport import SimTransport
from protocol import parse

class CoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.t=SimTransport();self.c=Controller(self.t,'SIMULATION',self.tmp.name);self.c.start();self.wait('READY')
    def tearDown(self):self.c.close();self.tmp.cleanup()
    def wait(self,state,seconds=4):
        end=time.monotonic()+seconds
        while time.monotonic()<end:
            if self.c.snapshot()['state']==state:return
            time.sleep(.03)
        self.fail(str(self.c.snapshot()))
    def run_item(self,scenario,state='READY'):
        before=self.c.snapshot()['total'];self.c.command('inject',{'scenario':scenario});end=time.monotonic()+4
        while time.monotonic()<end:
            d=self.c.snapshot()
            if d['total']>before and d['state']==state:return d['rows'][-1]
            time.sleep(.03)
        self.fail(str(self.c.snapshot()))
    def test_all_destinations_and_rejections(self):
        for scenario,dest in [('organic','WET'),('plastic','PLASTIC'),('paper','PAPER'),('metal','METAL'),('other','REJECT'),('uncertain','REJECT'),('camera','REJECT')]:
            self.assertEqual(self.run_item(scenario)['destination'],dest)
        self.assertEqual(self.c.snapshot()['completed'],7);self.assertIsNone(self.c.snapshot()['accuracy'])
    def test_timeout_and_recovery(self):
        r=self.run_item('timeout','FAULT');self.assertEqual(r['status'],'FAILED');self.assertEqual(r['timeout'],'Y')
        old=self.c.session;self.c.command('recover',{});self.wait('READY');self.assertNotEqual(old,self.c.session)
        self.assertEqual(self.run_item('metal')['destination'],'METAL')
    def test_verify_and_csv(self):
        r=self.run_item('paper');self.c.command('verify',dict(session=r['session'],cycle_id=r['cycle_id'],expected_destination='PAPER',actual_destination='PAPER',jam=False))
        self.assertEqual(self.c.snapshot()['verified'],1);self.assertIsNone(self.c.snapshot()['accuracy']);self.assertIn('PAPER',self.c.log_path.read_text())
    def test_stale_and_duplicate(self):
        self.t.messages.put('ITEM,oldsession,1,123');time.sleep(.12);self.assertEqual(self.c.snapshot()['state'],'READY')
        r=self.run_item('plastic');self.t.messages.put(f"ITEM,{r['session']},{r['cycle_id']},850");self.wait('FAULT');self.assertEqual(self.c.snapshot()['total'],1)
    def test_stop(self):
        self.c.command('stop',{});self.wait('FAULT');self.c.command('recover',{});self.wait('READY')
    def test_protocol_validation(self):
        self.assertEqual(parse('ITEM,session,1,1023')[-1],'1023')
        for bad in ['ITEM,s,1,9999','DONE,s,1,WRONG','ITEM,s,1','READY,<>']:
            with self.assertRaises(ValueError):parse(bad)
    def test_live_blocks_mock(self):
        self.c.close();self.t=SimTransport();self.c=Controller(self.t,'LIVE',self.tmp.name,classifier=lambda raw:dict(mock=True,ok=True,confidence=.99,destination='PAPER'));self.c.start();self.wait('READY');self.t.inject('paper',900);self.wait('FAULT');self.assertEqual(self.c.snapshot()['error'],'MOCK_MODEL_BLOCKED')
if __name__=='__main__':unittest.main()
