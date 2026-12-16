"""Hardware serial and deterministic simulator use the same wire protocol."""
import queue
import time

class SerialTransport:
    def __init__(self, port):
        import serial
        self.device = serial.Serial(port, 115200, timeout=0.05, write_timeout=1)
        self.buffer = bytearray()
        time.sleep(2.2)
        self.device.reset_input_buffer()
    def write(self, line):
        self.device.write((line+'\n').encode('ascii'))
    def read(self):
        self.buffer.extend(self.device.read(min(self.device.in_waiting or 1, 256)))
        if b'\n' in self.buffer:
            line, _, rest = self.buffer.partition(b'\n'); self.buffer = bytearray(rest)
            return line.decode('ascii', errors='replace').strip()
        if len(self.buffer)>256:
            self.buffer.clear(); raise ValueError('Oversized serial frame')
    def close(self): self.device.close()

class SimTransport:
    def __init__(self):
        self.messages = queue.Queue(); self.session = ''; self.cycle = 0
        self.active = None; self.pending = None; self.scenario = None
    def inject(self, scenario, raw):
        if self.active or not self.session: raise RuntimeError('Simulator busy')
        self.cycle += 1; self.active = str(self.cycle); self.scenario = scenario
        self.messages.put(f'ITEM,{self.session},{self.active},{raw}')
    def write(self, line):
        p = line.split(',')
        if p[0]=='SYNC':
            self.session=p[1]; self.active=None; self.pending=None
            self.messages.put(f'READY,{self.session}')
        elif p[0]=='SORT' and p[1]==self.session and p[2]==self.active and not self.pending:
            self.messages.put(f'ACK,{p[1]},{p[2]}')
            self.pending=(time.monotonic()+0.75,p[2],p[3])
        elif p[0]=='STOP' and p[1]==self.session:
            self.active=None; self.pending=None
    def read(self):
        if self.pending and time.monotonic()>=self.pending[0]:
            _,cid,dest=self.pending; self.pending=None; self.active=None
            if self.scenario=='timeout':
                self.messages.put(f'ERR,{self.session},{cid},TIMEOUT')
            else:
                self.messages.put(f'DONE,{self.session},{cid},{dest}')
                self.messages.put(f'CLEAR,{self.session}')
        try: return self.messages.get(timeout=.04)
        except queue.Empty: return None
    def close(self): pass
