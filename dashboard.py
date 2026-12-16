"""Loopback-only, dependency-free dashboard HTTP server."""
import csv, io, json, secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
from controller import FIELDS
ROOT=Path(__file__).resolve().parent

def make_server(controller, port):
    token=secrets.token_hex(24)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def reply(self,data,kind='application/json; charset=utf-8',status=200,headers=None):
            if not isinstance(data,bytes): data=json.dumps(data,allow_nan=False).encode()
            self.send_response(status); self.send_header('Content-Type',kind); self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('X-Frame-Options','DENY')
            for k,v in (headers or {}).items(): self.send_header(k,v)
            self.end_headers(); self.wfile.write(data)
        def valid_host(self): return self.headers.get('Host') in (f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}')
        def do_GET(self):
            if not self.valid_host(): return self.reply({'error':'Invalid host'},status=403)
            path=urlparse(self.path).path
            if path=='/api/state': return self.reply(controller.snapshot())
            if path=='/api/token': return self.reply({'token':token})
            if path=='/api/export':
                with controller.lock:
                    out=io.StringIO();w=csv.DictWriter(out,fieldnames=FIELDS,extrasaction='ignore');w.writeheader();w.writerows(controller.rows)
                return self.reply(out.getvalue().encode(),'text/csv; charset=utf-8',headers={'Content-Disposition':'attachment; filename="sorting-cycles.csv"'})
            if path=='/api/capture':
                latest=controller.snapshot()['latest'] or {}; name=latest.get('image_path')
                if name:
                    import vision
                    base=Path(vision.abs_path(vision.get_config()['captures_folder'])).resolve(); p=Path(name).resolve()
                    if p.is_relative_to(base) and p.suffix.lower()=='.jpg' and p.is_file(): return self.reply(p.read_bytes(),'image/jpeg')
                return self.reply({'error':'No capture'},status=404)
            assets={'/':('index.html','text/html'),'/style.css':('style.css','text/css'),'/app.js':('app.js','text/javascript')}
            if path in assets:
                name,kind=assets[path];return self.reply((ROOT/'web'/name).read_bytes(),kind+'; charset=utf-8')
            self.reply({'error':'Not found'},status=404)
        def do_POST(self):
            if not self.valid_host() or self.headers.get('X-Control-Token')!=token: return self.reply({'error':'Forbidden'},status=403)
            if self.path!='/api/action':return self.reply({'error':'Not found'},status=404)
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=8192:raise ValueError('Invalid length')
                data=json.loads(self.rfile.read(n));controller.command(data['action'],data)
                self.reply({'ok':True})
            except (ValueError,KeyError,TypeError,RuntimeError) as e:self.reply({'error':str(e)},status=400)
    return ThreadingHTTPServer(('127.0.0.1',port),Handler)
