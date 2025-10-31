import cv2
import numpy as np
import collections
import os, sys

INPUT_VIDEO  = r"C:\Users\Jashmine.P\LaneDetection\videos\solidYellowLeft.mp4"
OUTPUT_VIDEO = r"C:\Users\Jashmine.P\LaneDetection\outputs\lanes_plus_out.mp4"

# keep last N frames of line endpoints for smoothing
HISTORY = 10
left_hist  = collections.deque(maxlen=HISTORY)
right_hist = collections.deque(maxlen=HISTORY)

def color_threshold(img):
    """Combine yellow/white masks in HSV to emphasize lane paint."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # white mask (high V, low S)
    lower_w = np.array([0, 0, 200])
    upper_w = np.array([180, 30, 255])
    mask_w = cv2.inRange(hsv, lower_w, upper_w)

    # yellow mask
    lower_y = np.array([15, 80, 80])
    upper_y = np.array([35, 255, 255])
    mask_y = cv2.inRange(hsv, lower_y, upper_y)

    mask = cv2.bitwise_or(mask_w, mask_y)
    return mask

def region_of_interest(img, vertices):
    mask = np.zeros_like(img)
    cv2.fillPoly(mask, vertices, 255)
    return cv2.bitwise_and(img, mask)

def average_slope_intercept(lines, img_shape):
    left, right = [], []
    if lines is None: return None

    for x1,y1,x2,y2 in lines.reshape(-1,4):
        if x2 == x1: continue
        slope = (y2 - y1) / (x2 - x1)
        intercept = y1 - slope * x1
        if slope < -0.5: left.append((slope, intercept))
        elif slope > 0.5: right.append((slope, intercept))

    def line_from_avg(points, y1, y2, hist_deque):
        if not points: 
            return None
        avg = np.mean(points, axis=0)
        m, b = avg[0], avg[1]
        x1 = int((y1 - b) / m); x2 = int((y2 - b) / m)
        seg = np.array([x1, y1, x2, y2])
        hist_deque.append(seg)
        # smooth by averaging recent history
        smoothed = np.mean(np.stack(hist_deque), axis=0).astype(int)
        return smoothed

    h = img_shape[0]
    y_bottom, y_mid = h-1, int(h*0.60)

    left_line  = line_from_avg(left,  y_bottom, y_mid, left_hist)  if left  else (np.mean(left_hist,  axis=0).astype(int) if len(left_hist)>0  else None)
    right_line = line_from_avg(right, y_bottom, y_mid, right_hist) if right else (np.mean(right_hist, axis=0).astype(int) if len(right_hist)>0 else None)

    segs = [l for l in [left_line, right_line] if l is not None]
    return np.array(segs) if segs else None

def process_frame(frame):
    h, w = frame.shape[:2]

    # emphasize paint
    paint_mask = color_threshold(frame)

    # edges on masked image
    blur  = cv2.GaussianBlur(paint_mask, (5,5), 0)
    edges = cv2.Canny(blur, 50, 150)

    # ROI
    roi_vertices = np.array([[
        (int(0.10*w), h),
        (int(0.45*w), int(0.60*h)),
        (int(0.55*w), int(0.60*h)),
        (int(0.90*w), h)
    ]], dtype=np.int32)
    masked = region_of_interest(edges, roi_vertices)

    # Hough
    lines = cv2.HoughLinesP(masked, 1, np.pi/180, threshold=35, minLineLength=30, maxLineGap=120)
    lines = lines[:,0,:] if lines is not None else None

    averaged = average_slope_intercept(lines, frame.shape)

    overlay = frame.copy()
    if averaged is not None:
        for (x1,y1,x2,y2) in averaged:
            cv2.line(overlay, (x1,y1), (x2,y2), (0,255,255), 12)
    # light ROI wireframe
    cv2.polylines(overlay, roi_vertices, True, (255,0,0), 2)

    out = cv2.addWeighted(overlay, 0.9, frame, 0.1, 0)
    return out

def main():
    if not os.path.exists(INPUT_VIDEO):
        print("❌ Missing:", INPUT_VIDEO); sys.exit(1)
    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        print("❌ Cannot open video."); sys.exit(1)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    os.makedirs(os.path.dirname(OUTPUT_VIDEO), exist_ok=True)
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (w, h))

    print("🚀 Processing… Press Q to quit.")
    while True:
        ret, frame = cap.read()
        if not ret: break
        result = process_frame(frame)
        cv2.imshow("Lane Detection (Plus)", result)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        out.write(result)

    cap.release(); out.release(); cv2.destroyAllWindows()
    print("✅ Saved:", OUTPUT_VIDEO)

if __name__ == "__main__":
    main()
