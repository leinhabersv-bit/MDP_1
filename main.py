"""Run offline simulator (default) or calibrated live sorter."""
import argparse, webbrowser
from pathlib import Path
from controller import Controller
from transport import SerialTransport, SimTransport
from dashboard import make_server

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--live',action='store_true');p.add_argument('--model-verified',action='store_true',help='Confirm official LiteRT validation and physical tray tests for the selected model');p.add_argument('--port',help='Arduino serial port, e.g. COM4 or /dev/ttyACM0');p.add_argument('--http-port',type=int,default=8765);p.add_argument('--no-browser',action='store_true');p.add_argument('--calibration-confirmed',action='store_true',help='EEE verified firmware geometry, IR, wiring and probe configuration');a=p.parse_args()
    if a.live:
        if not a.port or not a.calibration_confirmed or not a.model_verified:p.error('Live requires --port, --calibration-confirmed and --model-verified')
        import vision
        cfg=vision.get_config()
        if cfg['use_mock_model'] or cfg['use_mock_camera']:p.error('Disable both mock flags before live mode')
        if cfg['probe']['contamination_rule_enabled']:p.error('Core has no independent probe-contact detection; keep contamination override disabled')
        model=vision.get_model()
        if sorted(model.labels)!=sorted(vision.VALID_LABELS):p.error('Model labels must contain exactly the five expected classes')
        vision.open_camera();vision.close_camera()
        transport=SerialTransport(a.port)
    else:transport=SimTransport()
    c=Controller(transport,'LIVE' if a.live else 'SIMULATION',Path(__file__).parent/'data')
    try: server=make_server(c,a.http_port)
    except Exception:transport.close();raise
    c.start(); url=f'http://127.0.0.1:{server.server_port}';print(f'{c.mode}: {url} (Ctrl+C to stop)',flush=True)
    if not a.no_browser:webbrowser.open(url)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close();c.close()
if __name__=='__main__':main()
