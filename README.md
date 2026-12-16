# RE:SORT / MDP_1
AI-assisted five-destination tabletop waste segregation. Designed for a five-member engineering team.

## Hosted dashboard
https://mdp-1.vercel.app — browser-only simulation. No hardware access or measured AI accuracy. Select a synthetic sample, observe the process, log a practice observation, export CSV. The simulator resets on refresh.

## Local controller
The Arduino communicates with Python over USB at 115200 baud. The UI uses a loopback-only HTTP server. Copy the AI/ML #2 team's original vision.py and evaluate.py from the supplied Vision & QA archive into the repository root if they are not yet present. The trained model and labels must be supplied separately.

Python 3.11:
```
python -m pip install -r requirements-simulation.txt
python main.py
```
Open http://127.0.0.1:8765. For live mode install requirements.txt. Do not use mock camera/model to drive hardware.

## Commissioning
Upload firmware/sorter/sorter.ino using Arduino IDE for Uno R3 only after EEE verifies wiring, actual selector positions, gate angles and IR polarity. CALIBRATED is deliberately false until verified. Use external regulated 5 V servo power, common ground and no backfeed. Keep contamination override disabled until independent contact evidence is available.

```
python main.py --live --port COM4 --calibration-confirmed
```
Replace COM4 with your actual serial port. Verify physical tray clearance before recovering. A software stop is not a physical emergency switch.

Protocol: SYNC,session → READY,session → ITEM,session,cycle,raw → SORT,session,cycle,destination → ACK,session,cycle → DONE,session,cycle,destination → CLEAR,session. ERR and STOP are fault paths. Never treat DONE as proof of correct physical routing.

## Acceptance
Perform 100 observed cycles, 20 per destination. Record failures, jams, intervention, measured latency and actual destination. 80% initial target; 90% and under three seconds are stretch goals, not measured performance. No live validation is claimed.
