import cv2, numpy as np, os
from pyzbar import pyzbar
from collections import deque

SAVE_DIR        = "qr_store"
TARGET_FILE     = os.path.join(SAVE_DIR, "target_colour.png")
TARGET_BIN_FILE = os.path.join(SAVE_DIR, "target_binary.png")
TARGET_TXT_FILE = os.path.join(SAVE_DIR, "target_text.txt")
SMOOTH_WINDOW   = 15
OUTPUT_SIZE     = 400
# Binary pixel match threshold (same QR in binary → usually >90%)
BINARY_THRESHOLD = 0.90
# Visual fallback threshold
VISUAL_THRESHOLD = 0.65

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

def warp(frame, pts):
    src = order_corners(pts)
    dst = np.array([[0,0],[OUTPUT_SIZE-1,0],
                    [OUTPUT_SIZE-1,OUTPUT_SIZE-1],[0,OUTPUT_SIZE-1]], dtype=np.float32)
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if H is None: return None
    return cv2.warpPerspective(frame, H, (OUTPUT_SIZE, OUTPUT_SIZE))

def to_binary(warped):
    """CLAHE → Otsu → pure B&W, strips all lighting variation"""
    gray  = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) if len(warped.shape)==3 else warped
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    eq    = clahe.apply(gray)
    _, b  = cv2.threshold(eq, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return b

def binary_similarity(a, b):
    """
    Pixel-level agreement on pure B&W images.
    Same QR → modules align → ~95%+ agreement.
    Different QR → random mismatch → ~50% (coin flip).
    Also tries inverted (handles polarity flip).
    """
    normal   = np.mean(a == b)
    inverted = np.mean(a == cv2.bitwise_not(b))
    return max(normal, inverted)

def orb_score(a, b):
    orb = cv2.ORB_create(nfeatures=500)
    bf  = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    k1, d1 = orb.detectAndCompute(a, None)
    k2, d2 = orb.detectAndCompute(b, None)
    if d1 is None or d2 is None or len(d1)<2 or len(d2)<2: return 0.0
    matches = bf.match(d1, d2)
    good    = [m for m in matches if m.distance < 60]
    return min(len(good)/max(len(k1),1), 1.0)

def ssim_score(a, b):
    c1, c2 = 6.5025, 58.5225
    g1, g2 = a.astype(np.float32), b.astype(np.float32)
    mu1 = cv2.GaussianBlur(g1,(11,11),1.5)
    mu2 = cv2.GaussianBlur(g2,(11,11),1.5)
    mu1_sq,mu2_sq,mu1_mu2 = mu1**2,mu2**2,mu1*mu2
    s1  = cv2.GaussianBlur(g1*g1,(11,11),1.5)-mu1_sq
    s2  = cv2.GaussianBlur(g2*g2,(11,11),1.5)-mu2_sq
    s12 = cv2.GaussianBlur(g1*g2,(11,11),1.5)-mu1_mu2
    num = (2*mu1_mu2+c1)*(2*s12+c2)
    den = (mu1_sq+mu2_sq+c1)*(s1+s2+c2)
    return float(np.clip((num/den).mean(),0,1))

def detect_all(frame):
    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    decoded = pyzbar.decode(gray)
    results = []
    for qr in decoded:
        pts  = np.array([[p.x,p.y] for p in qr.polygon], dtype=np.float32)
        if len(pts)==3: pts=np.append(pts,[pts[0]],axis=0)
        results.append((pts.reshape(4,2), qr.data.decode("utf-8")))
    return results

def draw_bar(frame, label, score, y, w, threshold):
    color = (0,255,0) if score >= threshold else (0,165,255)
    cv2.putText(frame, f"{label}: {score:.0%}", (10,y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)
    cv2.rectangle(frame,(155,y-12),(155+int(w*0.3),y-2),(50,50,50),-1)
    cv2.rectangle(frame,(155,y-12),(155+int(w*0.3*min(score,1)),y-2),color,-1)

def main():
    if not os.path.exists(TARGET_BIN_FILE):
        print("ERROR: No target found. Run capture.py first.")
        return

    target_bin = cv2.imread(TARGET_BIN_FILE, cv2.IMREAD_GRAYSCALE)
    target_bgr = cv2.imread(TARGET_FILE)
    thumb      = cv2.resize(target_bgr, (120,120))
    bin_thumb  = cv2.resize(cv2.cvtColor(target_bin, cv2.COLOR_GRAY2BGR),(120,120))

    target_text = ""
    if os.path.exists(TARGET_TXT_FILE):
        with open(TARGET_TXT_FILE) as f:
            target_text = f.read().strip()

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)

    smoother = Smoother()
    scores   = {}
    method   = "---"

    mode = "STRING" if target_text else "BINARY"
    print(f"Mode: {mode} matching  |  Q to quit")

    while True:
        ret, frame = cap.read()
        if not ret: break
        h, w = frame.shape[:2]

        detections = detect_all(frame)
        best_score = 0.0
        best_match = False
        best_offset= (0,0)

        for pts, data in detections:
            smoother.update(order_corners(pts))
            warped = warp(frame, smoother.smooth())
            if warped is None: continue

            cand_bin = to_binary(warped)

            # ── TIER 1: String match (if QR has readable text) ────────────────
            if target_text and data:
                total  = 1.0 if data.strip()==target_text else 0.0
                method = "STRING"
                scores = {"Binary px":total,"SSIM":total,"ORB":total,"COMBINED":total}

            # ── TIER 2: Binary pixel match (main path for visual-only QR) ─────
            else:
                bin_sc = binary_similarity(target_bin, cand_bin)
                ssim_v = ssim_score(target_bin.astype(np.float32),
                                    cand_bin.astype(np.float32))
                orb_v  = orb_score(target_bin, cand_bin)
                total  = 0.6*bin_sc + 0.25*ssim_v + 0.15*orb_v
                method = "BINARY"
                scores = {"Binary px":bin_sc,"SSIM":ssim_v,
                          "ORB":orb_v,"COMBINED":total}

            is_match = total >= (1.0 if method=="STRING" else BINARY_THRESHOLD)
            color    = (0,255,0) if is_match else (0,0,255)

            ordered = order_corners(pts).astype(np.int32)
            cv2.polylines(frame,[ordered.reshape(-1,1,2)],True,color,3)
            cx = int(np.mean(ordered[:,0]))
            cy = int(np.mean(ordered[:,1]))
            label = "✓ MATCH" if is_match else f"✗ {total:.0%}"
            cv2.putText(frame, label, (cx-45,cy-15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            # Binary candidate preview (bottom-right)
            bin_prev = cv2.resize(cv2.cvtColor(cand_bin,cv2.COLOR_GRAY2BGR),(120,120))
            frame[140:260, w-130:w-10] = bin_prev
            cv2.putText(frame,"CAND BIN",(w-128,275),
                        cv2.FONT_HERSHEY_SIMPLEX,0.38,(200,255,200),1)

            if total > best_score:
                best_score  = total
                best_match  = is_match
                best_offset = (cx-w//2, cy-h//2)

        # ── SCORE PANEL ───────────────────────────────────────────────────────
        cv2.rectangle(frame,(0,0),(370,130),(20,20,20),-1)
        cv2.putText(frame,f"Mode: {method}",(10,18),
                    cv2.FONT_HERSHEY_SIMPLEX,0.5,(200,200,200),1)
        th = BINARY_THRESHOLD if method=="BINARY" else 1.0
        for i,(lbl,val) in enumerate(scores.items()):
            draw_bar(frame, lbl, val, 40+i*25, w, th)

        # Target thumbnails
        frame[10:130,  w-260:w-140] = bin_thumb
        frame[10:130,  w-130:w-10]  = thumb
        cv2.putText(frame,"TGT BIN", (w-258,145),cv2.FONT_HERSHEY_SIMPLEX,0.35,(200,200,255),1)
        cv2.putText(frame,"TGT CLR", (w-128,145),cv2.FONT_HERSHEY_SIMPLEX,0.35,(200,200,255),1)

        # Banner
        if best_match:
            dx,dy=best_offset
            cv2.rectangle(frame,(0,h-42),(w,h),(0,160,0),-1)
            cv2.putText(frame,f"✓ MATCH {best_score:.0%} [{method}]  offset dx={dx} dy={dy}",
                        (10,h-12),cv2.FONT_HERSHEY_SIMPLEX,0.65,(255,255,255),2)
        elif detections:
            cv2.rectangle(frame,(0,h-42),(w,h),(0,0,160),-1)
            cv2.putText(frame,f"✗ DIFFERENT QR  Best: {best_score:.0%}",
                        (10,h-12),cv2.FONT_HERSHEY_SIMPLEX,0.65,(255,255,255),2)
        else:
            cv2.rectangle(frame,(0,h-42),(w,h),(40,40,40),-1)
            cv2.putText(frame,"Scanning — no QR in frame",
                        (10,h-12),cv2.FONT_HERSHEY_SIMPLEX,0.65,(150,150,150),1)

        cv2.imshow("QR Matcher — Aerothon 2026", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()