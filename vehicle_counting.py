import cv2
import time
import csv
from collections import defaultdict
from datetime import datetime
from ultralytics import YOLO

VEHICLE_CLASS_IDS = {2, 3, 5, 7}  # car, motorcycle, bus, truck in (yolov8n)


def open_source(src: str):
    if src.isdigit():
        return cv2.VideoCapture(int(src))
    return cv2.VideoCapture(src)


def get_capture_fps(cap: cv2.VideoCapture, fallback: float = 25.0):
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 1e-3:
        fps = fallback
    return fps


def make_writer(out_path: str, width: int, height: int, fps: float):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(out_path, fourcc, fps, (width, height))


def draw_fps(frame, fps_val: float):
    cv2.putText(frame, f"FPS: {fps_val:.1f}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)


def draw_timestamp(frame):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(frame, ts, (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)


def draw_line(frame, y_line: int):
    h, w = frame.shape[:2]
    cv2.line(frame, (0, y_line), (w, y_line), (255, 255, 0), 3)
    cv2.putText(frame, f"COUNT LINE (y={y_line})", (20, y_line - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)


def overlay_counts(frame, counts_total, counts_dir_total):
    h, w = frame.shape[:2]
    x0, y0 = w - 360, 20
    box_h = 280
    cv2.rectangle(frame, (x0, y0), (w - 20, y0 + box_h), (0, 0, 0), -1)
    cv2.rectangle(frame, (x0, y0), (w - 20, y0 + box_h), (255, 255, 255), 2)

    lines = []
    lines.append("COUNTS (Total)")
    for k in ["car", "motorcycle", "bus", "truck"]:
        lines.append(f"{k:11s}: {counts_total.get(k, 0)}")
    lines.append("")
    lines.append("DIRECTION")
    lines.append(f"Up   : {counts_dir_total.get('up', 0)}")
    lines.append(f"Down : {counts_dir_total.get('down', 0)}")

    y = y0 + 30
    for t in lines:
        cv2.putText(frame, t, (x0 + 15, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        y += 28


def minute_key_from_epoch(epoch_s: float) -> str:
    return datetime.fromtimestamp(epoch_s).strftime("%Y-%m-%d %H:%M")


def main():
    source = input("Enter video path / RTSP url / webcam index (0): ").strip() or "0"
    out_path = input("Output video path (e.g. output_phase3.mp4): ").strip() or "output_phase3.mp4"
    events_csv = input("Events CSV path (e.g. events.csv): ").strip() or "events.csv"
    summary_csv = input("Per-minute summary CSV path (e.g. summary.csv): ").strip() or "summary.csv"
    conf_thres = float(input("Confidence threshold (e.g. 0.25): ").strip() or "0.25")
    show = (input("Show window? (y/n): ").strip().lower() or "y") == "y"
    line_mode = (input("Counting line mode: auto/center/custom (default auto): ").strip().lower() or "auto")

    model = YOLO("yolov8n.pt")

    cap = open_source(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {source}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    if width == 0 or height == 0:
        ok, fr = cap.read()
        if not ok:
            raise RuntimeError("Could not read first frame to infer size.")
        height, width = fr.shape[:2]
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    in_fps = get_capture_fps(cap, fallback=25.0)
    writer = make_writer(out_path, width, height, in_fps)

    if line_mode == "center" or line_mode == "auto":
        y_line = height // 2
    elif line_mode == "custom":
        y_line = int(input(f"Enter y-line (0..{height-1}): ").strip())
        y_line = max(0, min(height - 1, y_line))
    else:
        y_line = height // 2

    prev_center_y = {}
    counted_ids = set()

    counts_total = defaultdict(int)
    counts_dir_total = defaultdict(int)

    per_min_class = defaultdict(lambda: defaultdict(int))
    per_min_dir = defaultdict(lambda: defaultdict(int))

    events = []

    alpha = 0.1
    fps_smooth = 0.0
    prev_time = time.time()

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        now = time.time()
        dt = now - prev_time
        prev_time = now
        instant_fps = (1.0 / dt) if dt > 1e-9 else 0.0
        fps_smooth = instant_fps if fps_smooth == 0 else (1 - alpha) * fps_smooth + alpha * instant_fps

        results = model.track(
            frame,
            persist=True,
            conf=conf_thres,
            iou=0.5,
            classes=list(VEHICLE_CLASS_IDS),
            tracker="bytetrack.yaml",
            verbose=False
        )

        r = results[0]
        annotated = frame.copy()

        draw_line(annotated, y_line)

        if r.boxes is not None and r.boxes.xyxy is not None and r.boxes.cls is not None:
            boxes_xyxy = r.boxes.xyxy.cpu().numpy()
            classes = r.boxes.cls.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy() if r.boxes.conf is not None else None
            track_ids = r.boxes.id.cpu().numpy() if r.boxes.id is not None else None

            for i, (xyxy, cls_id) in enumerate(zip(boxes_xyxy, classes)):
                x1, y1, x2, y2 = xyxy
                cls_id = int(cls_id)
                cls_name = model.names.get(cls_id, str(cls_id))
                conf = float(confs[i]) if confs is not None else 0.0
                tid = int(track_ids[i]) if track_ids is not None else -1

                x1i, y1i, x2i, y2i = int(x1), int(y1), int(x2), int(y2)
                cv2.rectangle(annotated, (x1i, y1i), (x2i, y2i), (0, 200, 255), 2)

                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                cv2.circle(annotated, (int(cx), int(cy)), 4, (0, 200, 255), -1)

                label = f"ID:{tid} {cls_name} {conf:.2f}"
                cv2.putText(annotated, label, (x1i, max(25, y1i - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2, cv2.LINE_AA)

                if tid != -1:
                    prev_y = prev_center_y.get(tid, None)
                    prev_center_y[tid] = cy

                    if prev_y is None:
                        continue

                    crossed = (prev_y < y_line and cy >= y_line) or (prev_y > y_line and cy <= y_line)

                    if crossed and tid not in counted_ids:
                        counted_ids.add(tid)

                        direction = "down" if (cy - prev_y) > 0 else "up"

                        counts_total[cls_name] += 1
                        counts_dir_total[direction] += 1

                        mkey = minute_key_from_epoch(now)
                        per_min_class[mkey][cls_name] += 1
                        per_min_dir[mkey][direction] += 1

                        events.append({
                            "timestamp": datetime.fromtimestamp(now).strftime("%Y-%m-%d %H:%M:%S"),
                            "minute": mkey,
                            "track_id": tid,
                            "class": cls_name,
                            "direction": direction,
                            "conf": f"{conf:.4f}",
                            "line_y": y_line
                        })

                        cv2.putText(annotated, f"COUNTED ({direction.upper()})",
                                    (x1i, min(height - 10, y2i + 25)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

        overlay_counts(annotated, counts_total, counts_dir_total)
        draw_fps(annotated, fps_smooth)
        draw_timestamp(annotated)

        writer.write(annotated)

        if show:
            cv2.imshow("Counting + Tracking", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    with open(events_csv, "w", newline="", encoding="utf-8") as f:
        writer_csv = csv.DictWriter(f, fieldnames=[
            "timestamp", "minute", "track_id", "class", "direction", "conf", "line_y"
        ])
        writer_csv.writeheader()
        writer_csv.writerows(events)

    class_order = ["car", "motorcycle", "bus", "truck"]
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["minute"] + class_order + ["up", "down", "total"]
        writer_csv = csv.DictWriter(f, fieldnames=fieldnames)
        writer_csv.writeheader()

        for minute in sorted(set(list(per_min_class.keys()) + list(per_min_dir.keys()))):
            row = {"minute": minute}
            total = 0
            for c in class_order:
                v = int(per_min_class[minute].get(c, 0))
                row[c] = v
                total += v
            row["up"] = int(per_min_dir[minute].get("up", 0))
            row["down"] = int(per_min_dir[minute].get("down", 0))
            row["total"] = total
            writer_csv.writerow(row)

    print(f"[DONE] Saved video: {out_path}")
    print(f"[DONE] Events CSV : {events_csv}  (each vehicle crossing)")
    print(f"[DONE] Summary CSV: {summary_csv} (counts per minute)")

if __name__ == "__main__":
    main()
