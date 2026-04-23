import cv2, numpy as np, os
from pyzbar import pyzbar
from collections import deque

SAVE_DIR        = "qr_store"
TARGET_FILE     = os.path.join(SAVE_DIR, "target_colour.png")
TARGET_BIN_FILE = os.path.join(SAVE_DIR, "target_binary.png")
TARGET_TXT_FILE = os.path.join(SAVE_DIR, "target_text.txt")
REQUIRED_FRAMES = 100
SMOOTH_WINDOW   = 15
OUTPUT_SIZE     = 400
os.makedirs(SAVE_DIR, exist_ok=True)

def detect(frame):
    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    decoded = pyzbar.decode(gray)
    if not decoded:
        return None, None
    qr  = decoded[0]
    pts = np.array([[p.x, p.y] for p in qr.polygon], dtype=np.float32)
    if len(pts) == 3:
        pts = np.append(pts, [pts[0]], axis=0)
    data = qr.data.decode("utf-8") if qr.data else ""
    return pts.reshape(4, 2), data

def order_corners(pts):
    pts  = pts.reshape(4, 2).astype(np.float32)
    rect = np.zeros((4, 2), dtype=np.float32)
    s       = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff    = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

class Smoother:
    def __init__(self):
        self.h = deque(maxlen=SMOOTH_WINDOW)
    def update(self, pts): self.h.append(pts.copy())
    def smooth(self): return np.mean(self.h, axis=0).astype(np.float32) if self.h else None
    def reset(self): self.h.clear()

def warp(frame, pts):
    src = order_corners(pts)
    dst = np.array([[0,0],[OUTPUT_SIZE-1,0],
                    [OUTPUT_SIZE-1,OUTPUT_SIZE-1],[0,OUTPUT_SIZE-1]], dtype=np.float32)
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if H is None: return None
    return cv2.warpPerspective(frame, H, (OUTPUT_SIZE, OUTPUT_SIZE))

def to_binary(warped):
    """
    KEY STEP: Removes all lighting variation.
    CLAHE equalises uneven illumination,
    Otsu finds the optimal black/white threshold automatically.
    Result: pure 0 or 255 per pixel — identical regardless of lighting.
    """
    gray  = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    eq    = clahe.apply(gray)
    _, binary = cv2.threshold(eq, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)

    smoother     = Smoother()
    stable_count = 0
    saved        = False
    last_warped  = None
    last_data    = ""

    print(f"Hold QR for {REQUIRED_FRAMES} frames. R=reset Q=quit")

    while True:
        ret, frame = cap.read()
        if not ret: break
        h, w = frame.shape[:2]

        pts, data = detect(frame)

        if pts is not None:
            stable_count += 1
            smoother.update(order_corners(pts))
            warped = warp(frame, smoother.smooth())

            if warped is not None:
                last_warped = warped
                last_data   = data or ""

                # Show binary preview so you can verify clean capture
                binary  = to_binary(warped)
                bin_bgr = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
                preview = cv2.resize(bin_bgr, (150,150))
                frame[10:160, w-160:w-10] = preview
                cv2.putText(frame,"BINARY PREVIEW",(w-158,175),
                            cv2.FONT_HERSHEY_SIMPLEX,0.38,(200,200,255),1)

            ordered = order_corners(pts).astype(np.int32)
            cv2.polylines(frame,[ordered.reshape(-1,1,2)],True,(0,255,0),2)

            ratio = min(stable_count/REQUIRED_FRAMES, 1.0)
            cv2.rectangle(frame,(0,h-28),(w,h),(40,40,40),-1)
            cv2.rectangle(frame,(0,h-28),(int(w*ratio),h),(0,200,0),-1)
            cv2.putText(frame,f"Locking: {stable_count}/{REQUIRED_FRAMES} ({ratio:.0%})",
                        (10,h-8),cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),1)

            status = f"Text: '{data[:30]}'" if data else "No readable text — visual match only"
            cv2.putText(frame, status, (10,38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,255,0), 2)

            if stable_count >= REQUIRED_FRAMES and not saved and last_warped is not None:
                binary = to_binary(last_warped)
                cv2.imwrite(TARGET_FILE,     last_warped)
                cv2.imwrite(TARGET_BIN_FILE, binary)
                with open(TARGET_TXT_FILE, "w") as f:
                    f.write(last_data)
                saved = True
                print(f"\n✅ SAVED!")
                print(f"   Text    : '{last_data}' (empty = visual-only mode)")
                print(f"   Colour  : {TARGET_FILE}")
                print(f"   Binary  : {TARGET_BIN_FILE}")

        else:
            if stable_count > 0:
                print(f"   Lost at frame {stable_count} — reset")
            stable_count = 0
            smoother.reset()
            cv2.putText(frame,"No QR detected",
                        (10,38),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,0,255),2)
            cv2.rectangle(frame,(0,h-28),(w,h),(40,40,40),-1)

        if saved:
            cv2.rectangle(frame,(0,0),(w,52),(0,130,0),-1)
            cv2.putText(frame,"SAVED ✓  Run matcher.py  |  Q to quit",
                        (10,35),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

        cv2.imshow("QR Capture", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        if key == ord('r'):
            stable_count=0; saved=False; last_warped=None; smoother.reset()
            print("Reset!")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()