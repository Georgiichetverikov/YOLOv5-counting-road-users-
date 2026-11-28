"""First stage: inspect supplied traffic videos, extract 8+2 original PNG frames."""
import csv
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
TRUTH = ROOT / "truth"
# Extra frames are initial candidates to inspect and justify manually.
CHALLENGING = {
    "tune": [(460, "pedestrians close to tall post; possible occlusion"),
             (860, "several distant cyclists and pedestrians")],
    "test": [(850, "partly cut-off foreground car and distant traffic"),
             (1100, "foreground cars and small distant objects")],
}
CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]

def extract():
    TRUTH.mkdir(exist_ok=True)
    records = []
    reference = None
    for name in ("tune", "test"):
        video = DATA / (name + ".mp4")
        if not video.exists():
            raise SystemExit(f"Video not found: {video}. Copy {name}.mp4 to data/ first.")
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video: {video}")
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0 or n <= 0:
            raise RuntimeError("Invalid FPS or frame count")
        props = (w, h, round(fps, 4))
        if reference is not None and props != reference:
            print(f"WARNING: video properties differ: {props} vs {reference}")
        reference = reference or props
        uniform = [min(n-1, round((i + .5)*n/8)) for i in range(8)]
        extra = CHALLENGING[name]
        if any(fr in uniform for fr, _ in extra):
            raise AssertionError("Challenging frames must not duplicate uniform samples")
        selections = [(f, "uniform", f"midpoint of interval {i+1}/8") for i, f in enumerate(uniform)]
        selections += [(f, "challenging_candidate", reason) for f,reason in extra]
        folder = TRUTH/"frames"/name
        folder.mkdir(parents=True,exist_ok=True)
        thumbs=[]
        for frame_id, group, reason in selections:
            if frame_id >= n:
                raise RuntimeError(f"Frame {frame_id} out of range for {name}")
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Can't read frame {frame_id} from {name}")
            output = folder/f"{frame_id}.png"
            if not cv2.imwrite(str(output),frame):
                raise RuntimeError(f"Can't save {output}")
            records.append([name,frame_id,f"{frame_id/fps:.2f}",group,reason,"not_yet_confirmed"])
            small = cv2.resize(frame,(480,270),interpolation=cv2.INTER_AREA)
            cv2.rectangle(small,(0,0),(479,23),(250,250,250),-1)
            cv2.putText(small,f"{name} | {frame_id} | {frame_id/fps:.1f}s | {group[:7]}",(8,16),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),1,cv2.LINE_AA)
            thumbs.append(small)
        sheet = cv2.vconcat([cv2.hconcat(thumbs[i:i+2]) for i in range(0,len(thumbs),2)])
        cv2.imwrite(str(TRUTH/f"preview_{name}.jpg"),sheet)
        # Prepare a control-frame illustration; final counting segment requires confirmation.
        mid = uniform[3]
        cap.set(cv2.CAP_PROP_POS_FRAMES,mid)
        ok, frame = cap.read()
        if ok:
            cv2.line(frame,(w//2,0),(w//2,h-1),(255,160,0),3)
            cv2.putText(frame,f"Control line: x={w//2}",(18,40),cv2.FONT_HERSHEY_SIMPLEX,1,(0,200,255),2)
            cv2.imwrite(str(TRUTH/f"control_line_{name}.png"),frame)
        cap.release()
        print(f"{name}: {w}x{h}, {fps:.2f} fps, {n} frames, {n/fps:.2f} s")
        print(f"  selected 8 uniform: {uniform}")
        print(f"  challenging candidates: {[f for f,_ in extra]}")
    with (TRUTH/"frame_selection.csv").open('w',newline='',encoding='utf-8') as fd:
        writer=csv.writer(fd)
        writer.writerow(["video_id","frame","time_s","group","reason","checked"])
        writer.writerows(records)
    print("SUCCESS: 20 full-size PNGs, 2 previews, 2 control line images.")
    print("Next: inspect previews and confirm which extra frames are challenging.")

if __name__ == "__main__":
    extract()
