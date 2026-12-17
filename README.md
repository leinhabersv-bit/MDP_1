# RE:SORT / MDP_1
AI-assisted five-destination tabletop waste segregation. Designed for a five-member engineering team.

## Hosted dashboard
https://mdp-1.vercel.app — browser-only simulation. No hardware access or measured AI accuracy. Select a synthetic sample, observe the process, log a practice observation, export CSV. The simulator resets on refresh.

## Local controller
The Arduino communicates with Python over USB at 115200 baud. The UI uses a loopback-only HTTP server. The V3 Vision API, label mapping, configuration and audit records are in this repository. The exact model binaries and any remaining release files are supplied separately in RE-SORT_AI_V3_Integrated.zip; see models/release_manifest.json for checksums.

Python 3.11:
```
python -m pip install -r requirements-simulation.txt
python main.py
```
Open http://127.0.0.1:8765. For live mode install requirements.txt. Do not use mock camera/model to drive hardware.

## Commissioning
Upload firmware/sorter/sorter.ino using Arduino IDE for Uno R3 only after EEE verifies wiring, actual selector positions, gate angles and IR polarity. CALIBRATED is deliberately false until verified. Use external regulated 5 V servo power, common ground and no backfeed. Keep contamination override disabled until independent contact evidence is available.

```
python main.py --live --port COM4 --calibration-confirmed --model-verified
```
Replace COM4 with your actual serial port. Verify physical tray clearance before recovering. A software stop is not a physical emergency switch.

Protocol: SYNC,session → READY,session → ITEM,session,cycle,raw → SORT,session,cycle,destination → ACK,session,cycle → DONE,session,cycle,destination → CLEAR,session. ERR and STOP are fault paths. Never treat DONE as proof of correct physical routing.

## Acceptance
Perform 100 observed cycles, 20 per destination. Record failures, jams, intervention, measured latency and actual destination. 80% initial target; 90% and under three seconds are stretch goals, not measured performance. No live validation is claimed.

## V3 integration release
91% classification on the reused 100-image validation set (84% original, 89% V2); 86% camera-only routing, four wrong non-reject commands at threshold 0.70. Official LiteRT and physical accuracy are unverified. The hosted dashboard remains a browser simulation. For the complete local package, extract the separately supplied V3 ZIP and run `python RE-SORT-V3/tools/install_overlay.py /path/to/MDP_1 --apply` from its parent directory. Review git diff before staging. The overlay preserves the website. Use `git add -f models/model.tflite models/model_original.tflite models/model_v2_89.tflite` to explicitly include the three binaries in a future commit.

The repository includes evaluate.py and the original offline model audit and training scripts. Run the model-dependent tools only after copying the real binaries into models/. The independent validation and physical release gates remain outstanding.
