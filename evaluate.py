"""
evaluate.py  -  QA tools for CSE AI/ML #2 (Vision & QA)

COMMANDS (run from the folder that contains vision.py and this file)

  1) Photograph the independent test set with the real tray camera:
       python evaluate.py collect --label PLASTIC --item blue_bottle_cap
     SPACE = save a photo, Q = finish this item.

  2) Tune the confidence threshold on AI/ML #1's VALIDATION images (never the test set):
       python evaluate.py sweep --data validation_dataset

  3) Test the model on the independent test set
     (confusion matrix, per-class results, copies of wrong predictions):
       python evaluate.py test --data test_dataset --out results_model_test

  4) Create the blank, shuffled sheet for the 100-cycle acceptance test:
       python evaluate.py plan --log acceptance_log.csv

  5) Calculate acceptance results after all cycles are filled in:
       python evaluate.py acceptance --log acceptance_log.csv --out results_acceptance

Dataset folder layout used by collect / sweep / test:
    <folder>/ORGANIC/*.jpg   <folder>/PLASTIC/*.jpg   <folder>/PAPER/*.jpg
    <folder>/METAL/*.jpg     <folder>/OTHER/*.jpg
"""

import argparse
import csv
import os
import random
import shutil
import sys
from datetime import datetime

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")  # save pictures to files, no pop-up windows needed
import matplotlib.pyplot as plt

import vision

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
LABELS = vision.VALID_LABELS
DESTINATIONS = vision.DESTINATIONS
LOG_COLUMNS = ["cycle_id", "expected_destination", "item_description", "actual_destination",
               "predicted_label", "confidence", "probe_raw", "latency_s", "jam", "timeout",
               "manual_intervention", "notes"]


# ----------------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------------
def write_report(path, lines):
    text = "\n".join(lines)
    print(text)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")


def plot_confusion(cm, row_labels, col_labels, title, path, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(1.3 * len(col_labels) + 2.5, 1.1 * len(row_labels) + 2))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=30, ha="right")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)
    vmax = cm.max() if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if vmax and cm[i, j] > vmax / 2 else "black"
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", color=color)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def load_dataset(folder):
    if not os.path.isdir(folder):
        sys.exit(f"Folder not found: {folder}")
    samples = []
    for name in sorted(os.listdir(folder)):
        sub = os.path.join(folder, name)
        if not os.path.isdir(sub):
            continue
        label = vision.canonical_label(name)
        if label not in LABELS:
            print(f"  skipping folder '{name}' (not one of {LABELS})")
            continue
        for file in sorted(os.listdir(sub)):
            if file.lower().endswith(IMAGE_EXTS):
                samples.append((os.path.join(sub, file), label))
    if not samples:
        sys.exit(f"No images found inside {folder}/<LABEL>/ folders")
    return samples


def get_real_model(allow_mock):
    if vision.get_config()["use_mock_model"] and not allow_mock:
        sys.exit("vision_config.json still has \"use_mock_model\": true. Mock answers are random and "
                 "must never be reported. Set it to false once the real model is in models/ "
                 "(use --allow-mock only to check that this script runs).")
    try:
        return vision.get_model()
    except vision.VisionError as e:
        sys.exit(f"Could not load the model: {e}")


def predict_all(samples, model):
    rows = []
    for i, (path, true_label) in enumerate(samples, 1):
        image = vision.imread_any(path)
        if image is None:
            rows.append({"path": path, "true": true_label, "pred": "ERROR", "conf": 0.0})
            continue
        pred, conf, _ = model.predict(image)
        rows.append({"path": path, "true": true_label, "pred": pred, "conf": conf})
        if i % 25 == 0:
            print(f"  {i}/{len(samples)} images done")
    return rows


def route(pred, conf, threshold):
    """Destination using the camera only (probe ignored), same order as vision.decide()."""
    if pred not in LABELS or pred == "OTHER" or conf < threshold:
        return vision.REJECT
    return vision.LABEL_TO_DESTINATION[pred]


def expected_destination(true_label):
    return vision.LABEL_TO_DESTINATION.get(true_label, vision.REJECT)


# ----------------------------------------------------------------------------
# 1) collect
# ----------------------------------------------------------------------------
def register_item(data_folder, item, label):
    path = os.path.join(data_folder, "items.csv")
    rows = []
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    for row in rows:
        if row["item"] == item and row["label"] != label:
            print(f"WARNING: '{item}' is already registered as {row['label']}. Use a different item name.")
        if row["item"] == item and row["label"] == label:
            return
    is_new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["item", "label", "date_added"])
        writer.writerow([item, label, datetime.now().strftime("%Y-%m-%d %H:%M")])


def cmd_collect(args):
    label = args.label.strip().upper()
    if label not in LABELS:
        sys.exit(f"--label must be one of {LABELS}")
    item = "".join(c if c.isalnum() or c in "-_" else "_" for c in args.item.strip()).strip("_")
    if not item:
        sys.exit("Give a short item name, e.g. --item blue_bottle_cap")
    folder = os.path.join(args.data, label)
    os.makedirs(folder, exist_ok=True)
    register_item(args.data, item, label)
    saved = len([f for f in os.listdir(folder) if f.startswith(item + "_")])
    print(f"Collecting {label} / {item} into {folder}  (already saved: {saved})")
    print("Change the item's position/angle between photos. SPACE = save, Q = done.")
    window = "Collect test photos (SPACE = save, Q = done)"
    try:
        while True:
            frame = vision.crop_frame(vision.read_frame())
            show = frame.copy()
            cv2.putText(show, f"{label} | {item} | saved {saved}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.imshow(window, show)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                name = f"{item}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}.jpg"
                vision.imwrite_any(os.path.join(folder, name), frame)
                saved += 1
                print(f"  saved {name}")
            elif key in (ord("q"), ord("Q")):
                break
    except vision.VisionError as e:
        print("Camera problem:", e)
    finally:
        vision.close_camera()
        cv2.destroyAllWindows()
    print(f"Done. {saved} photos of {item}.")


# ----------------------------------------------------------------------------
# 2) sweep
# ----------------------------------------------------------------------------
def cmd_sweep(args):
    model = get_real_model(args.allow_mock)
    samples = load_dataset(args.data)
    print(f"Predicting {len(samples)} validation images ...")
    rows = predict_all(samples, model)
    os.makedirs(args.out, exist_ok=True)
    lines = [f"Threshold sweep on {args.data} ({len(rows)} images). Camera only, probe ignored.",
             "Use VALIDATION images from AI/ML #1. Never tune on the independent test set.", "",
             "threshold | correct routing % | wrong bin (bad) | rejected"]
    table = []
    for t in np.round(np.arange(0.50, 0.96, 0.05), 2):
        correct = wrong_bin = rejected = 0
        for r in rows:
            dest = route(r["pred"], r["conf"], t)
            exp = expected_destination(r["true"])
            if dest == exp:
                correct += 1
            elif dest == vision.REJECT:
                rejected += 1
            else:
                wrong_bin += 1
        pct = 100.0 * correct / len(rows)
        table.append([t, round(pct, 1), wrong_bin, rejected])
        lines.append(f"   {t:.2f}   |      {pct:5.1f}       |      {wrong_bin:3d}        |   {rejected:3d}")
    lines += ["", "Pick the lowest threshold where 'wrong bin' is acceptably small; a wrong bin is worse",
              "than a reject. Put it in vision_config.json as confidence_threshold and note why."]
    with open(os.path.join(args.out, "sweep.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["threshold", "correct_routing_pct", "wrong_bin", "rejected"])
        writer.writerows(table)
    write_report(os.path.join(args.out, "sweep_report.txt"), lines)


# ----------------------------------------------------------------------------
# 3) test
# ----------------------------------------------------------------------------
def cmd_test(args):
    model = get_real_model(args.allow_mock)
    cfg = vision.get_config()
    threshold = float(cfg["confidence_threshold"])
    samples = load_dataset(args.data)
    print(f"Predicting {len(samples)} test images ...")
    rows = predict_all(samples, model)

    os.makedirs(args.out, exist_ok=True)
    wrong_dir = os.path.join(args.out, "wrong_predictions")
    if os.path.isdir(wrong_dir):
        shutil.rmtree(wrong_dir)
    os.makedirs(wrong_dir)

    n = len(LABELS)
    cm = np.zeros((n, n), dtype=int)
    for r in rows:
        if r["pred"] in LABELS:
            cm[LABELS.index(r["true"]), LABELS.index(r["pred"])] += 1
    unreadable = sum(1 for r in rows if r["pred"] == "ERROR")
    correct = sum(1 for r in rows if r["pred"] == r["true"])
    plot_confusion(cm, LABELS, LABELS, f"Model confusion matrix ({len(rows)} supplied images)",
                   os.path.join(args.out, "confusion_matrix.png"), "Predicted label", "True label")

    route_ok = wrong_bin = needless_reject = 0
    with open(os.path.join(args.out, "results.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "true_label", "predicted_label", "confidence", "label_correct",
                         "destination_at_threshold", "expected_destination", "routing_correct"])
        for r in rows:
            dest = route(r["pred"], r["conf"], threshold)
            exp = expected_destination(r["true"])
            if dest == exp:
                route_ok += 1
            elif dest == vision.REJECT:
                needless_reject += 1
            else:
                wrong_bin += 1
            writer.writerow([r["path"], r["true"], r["pred"], f"{r['conf']:.4f}",
                             r["pred"] == r["true"], dest, exp, dest == exp])
            if r["pred"] != r["true"]:
                name = f"{r['true']}_as_{r['pred']}_{r['conf']:.2f}_{os.path.basename(r['path'])}"
                shutil.copy(r["path"], os.path.join(wrong_dir, name))

    total = len(rows)
    lines = [f"MODEL TEST REPORT  {datetime.now().strftime('%Y-%m-%d %H:%M')}",
             f"Data: {args.data}   Model: {cfg['model_path']}   Images: {total}   Unreadable: {unreadable}",
             "", f"Label accuracy (top-1): {correct}/{total} = {100.0 * correct / total:.1f}%", "",
             "Per class:  class     support  precision  recall  F1"]
    for i, label in enumerate(LABELS):
        support = int(cm[i].sum()) + sum(1 for r in rows if r["true"] == label and r["pred"] == "ERROR")
        tp = int(cm[i, i])
        predicted = int(cm[:, i].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        lines.append(f"            {label:8s}  {support:5d}    {precision:6.2f}   {recall:6.2f}  {f1:5.2f}")
    lines += ["", f"Routing at confidence threshold {threshold:.2f} (camera only, probe ignored):",
              f"  correct destination: {route_ok}/{total} = {100.0 * route_ok / total:.1f}%",
              f"  wrong bin:           {wrong_bin}",
              f"  unnecessary reject:  {needless_reject}", "",
              "Wrong predictions copied to: " + wrong_dir,
              "This is model-level evidence only. End-to-end accuracy comes from the 100-cycle test."]
    write_report(os.path.join(args.out, "report.txt"), lines)


# ----------------------------------------------------------------------------
# 4) plan
# ----------------------------------------------------------------------------
def cmd_plan(args):
    if os.path.exists(args.log) and not args.overwrite:
        sys.exit(f"{args.log} already exists. Add --overwrite only if you really want to replace it.")
    expected = [d for d in DESTINATIONS for _ in range(args.per_class)]
    random.shuffle(expected)  # mixed order, so the system cannot benefit from repeats
    with open(args.log, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(LOG_COLUMNS)
        for i, dest in enumerate(expected, 1):
            writer.writerow([f"{i:03d}", dest] + [""] * (len(LOG_COLUMNS) - 2))
    print(f"Created {args.log} with {len(expected)} cycles ({args.per_class} per destination, shuffled).")


# ----------------------------------------------------------------------------
# 5) acceptance
# ----------------------------------------------------------------------------
def is_yes(value):
    return str(value or "").strip().upper() in ("Y", "YES", "1", "TRUE")


def cmd_acceptance(args):
    if not os.path.exists(args.log):
        sys.exit(f"Not found: {args.log}")
    with open(args.log, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if any((r.get("mode") or "").upper() == "SIMULATION" for r in rows):
        sys.exit("Simulation logs are not physical acceptance evidence.")
    attempts, not_run, unknown_values = [], 0, set()
    for r in rows:
        expected = (r.get("expected_destination") or "").strip().upper()
        actual = (r.get("actual_destination") or "").strip().upper()
        touched = actual or is_yes(r.get("jam")) or is_yes(r.get("timeout")) or is_yes(r.get("manual_intervention"))
        if not expected or not touched:
            not_run += 1
            continue
        if actual not in DESTINATIONS:
            if actual:
                unknown_values.add(actual)
            actual = "NO_BIN"
        r["_exp"], r["_act"] = expected, actual
        r["_ok"] = (actual == expected and not is_yes(r.get("jam")) and not is_yes(r.get("timeout"))
                    and not is_yes(r.get("manual_intervention")) and r.get("status", "COMMANDED") == "COMMANDED")
        attempts.append(r)
    if not attempts:
        sys.exit("No completed cycles found in the log.")

    os.makedirs(args.out, exist_ok=True)
    cols = DESTINATIONS + ["NO_BIN"]
    cm = np.zeros((len(DESTINATIONS), len(cols)), dtype=int)
    for r in attempts:
        if r["_exp"] in DESTINATIONS:
            cm[DESTINATIONS.index(r["_exp"]), cols.index(r["_act"])] += 1
    plot_confusion(cm, DESTINATIONS, cols, f"End-to-end routing ({len(attempts)} cycles)",
                   os.path.join(args.out, "acceptance_confusion.png"),
                   "Actual destination (observed)", "Expected destination")

    total = len(attempts)
    correct = sum(r["_ok"] for r in attempts)
    jams = sum(is_yes(r.get("jam")) for r in attempts)
    timeouts = sum(is_yes(r.get("timeout")) for r in attempts)
    manual = sum(is_yes(r.get("manual_intervention")) for r in attempts)
    false_reject = sum(1 for r in attempts if r["_exp"] != vision.REJECT and r["_act"] == vision.REJECT)
    missed_reject = sum(1 for r in attempts if r["_exp"] == vision.REJECT and r["_act"] in DESTINATIONS[:4])
    latencies = []
    for r in attempts:
        try:
            latencies.append(float(r.get("latency_s")))
        except (TypeError, ValueError):
            pass

    accuracy = 100.0 * correct / total
    lines = [f"ACCEPTANCE TEST REPORT  {datetime.now().strftime('%Y-%m-%d %H:%M')}",
             f"Log: {args.log}   Completed cycles: {total}   Not yet run: {not_run}", "",
             "A cycle counts as correct only if the item was SEEN in the expected bin with no jam,",
             "no timeout and no manual help. Every failure stays in the denominator.", "",
             f"End-to-end accuracy = {correct} / {total} x 100 = {accuracy:.1f}%",
             f"Initial target 80%: {'MET' if accuracy >= 80 else 'NOT MET'}   "
             f"(90%+ is a stretch goal; report only what was measured)", "",
             "Per expected destination:"]
    for d in DESTINATIONS:
        group = [r for r in attempts if r["_exp"] == d]
        ok = sum(r["_ok"] for r in group)
        lines.append(f"  {d:8s} {ok:3d}/{len(group):3d}" + (f" = {100.0 * ok / len(group):5.1f}%" if group else ""))
    lines += ["", f"False rejects (good item sent to REJECT): {false_reject}",
              f"Missed rejects (REJECT item sent to a bin): {missed_reject}",
              f"Jams: {jams} ({100.0 * jams / total:.1f}%)   Timeouts: {timeouts}   Manual interventions: {manual}"]
    if latencies:
        lines.append(f"Latency (detection -> gate closed): average {np.mean(latencies):.2f} s, "
                     f"max {np.max(latencies):.2f} s over {len(latencies)} cycles; "
                     f"under 3 s on average: {'yes' if np.mean(latencies) < 3 else 'no'}")
    else:
        lines.append("Latency: no numeric latency_s values in the log.")
    if unknown_values:
        lines.append(f"WARNING: unrecognised actual_destination values counted as NO_BIN: {sorted(unknown_values)}")
    write_report(os.path.join(args.out, "acceptance_report.txt"), lines)


# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="QA tools for the Smart Waste Segregator vision module")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("collect", help="photograph independent test items with the tray camera")
    p.add_argument("--label", required=True)
    p.add_argument("--item", required=True)
    p.add_argument("--data", default="test_dataset")
    p.set_defaults(func=cmd_collect)

    p = sub.add_parser("sweep", help="try several confidence thresholds on validation images")
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="results_sweep")
    p.add_argument("--allow-mock", action="store_true")
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("test", help="confusion matrix and per-class results on the independent test set")
    p.add_argument("--data", default="test_dataset")
    p.add_argument("--out", default="results_model_test")
    p.add_argument("--allow-mock", action="store_true")
    p.set_defaults(func=cmd_test)

    p = sub.add_parser("plan", help="create the shuffled 100-cycle acceptance log")
    p.add_argument("--log", default="acceptance_log.csv")
    p.add_argument("--per-class", type=int, default=20)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("acceptance", help="calculate results from the filled acceptance log")
    p.add_argument("--log", default="acceptance_log.csv")
    p.add_argument("--out", default="results_acceptance")
    p.set_defaults(func=cmd_acceptance)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
