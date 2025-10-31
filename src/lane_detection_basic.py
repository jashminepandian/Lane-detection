import cv2
import numpy as np
import os
import sys

# =============== Config ===============
INPUT_VIDEO  = r"C:\Users\Jashmine.P\LaneDetection\videos\solidWhiteRight.mp4"   # change if needed
OUTPUT_VIDEO = r"C:\Users\Jashmine.P\LaneDetection\outputs\lanes_basic_out.mp4"
# ======================================

def region_of_interest(img, vertices):
    mask = np.zeros_like(img)
    if len(img.shape) > 2:
        channel_count = img.shape[2]
        ignore_mask_color = (255,) * channel_count
    else:
        ignore_mask_color = 255
    cv2.fillPoly(mask, vertices, ignore_mask_color)
    masked = cv2.bitwise_and(img, mask)
    return masked

def draw_lines(img, lines, color=(0,255,0), thickness=8):
    if lines is None:
        return img
    img = img.copy()
    for x1,y1,x2,y2 in lines:
        cv2.line(img, (x1,y1), (x2,y2), color, thickness)
    return img

def average_slope_intercept(lines, img_shape):
    """
    Separate left/right by slope, average each side, and extrapolate to
    the bottom and mid-height of the frame for stabilization.
    """
    left, right = [], []
    if lines is None: 
        return None

    for x1,y1,x2,y2 in lines.reshape(-1,4):
        if x2 == x1: 
            continue
        slope = (y2 - y1) / (x2 - x1)
        intercept = y1 - slope * x1
        # Heuristic slope thresholds to filter near-horizontal noise
        if slope < -0.5:
            left.append((slope, intercept))
        elif slope > 0.5:
            right.append((slope, intercept))

    def make_points(slope, intercept, y1, y2):
        # x = (y - b) / m
        x1 = int((y1 - intercept) / slope)
        x2 = int((y2 - intercept) / slope)
        return np.array([x1, y1, x2, y2])

    height = img_shape[0]
    y_bottom = height - 1
    y_mid    = int(height * 0.60)

    line_segments = []

    if left:
        left_avg = np.mean(left, axis=0)
        line_segments.append(make_points(left_avg[0], left_avg[1], y_bottom, y_mid))
    if right:
        right_avg = np.mean(right, axis=0)
        line_segments.append(make_points(right_avg[0], right_avg[1], y_bottom, y_mid))

    if len(line_segments) == 0:
        return None
    return np.array(line_segments)

def process_frame(frame):
    # 1) Preprocess
    h, w = frame.shape[:2]
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur  = cv2.GaussianBlur(gray, (5,5), 0)
    edges = cv2.Canny(blur, 50, 150)

    # 2) ROI (trapezoid covering bottom half of the frame)
    roi_vertices = np.array([[
        (int(0.10*w), h),     # bottom-left
        (int(0.45*w), int(0.60*h)),  # top-left
        (int(0.55*w), int(0.60*h)),  # top-right
        (int(0.90*w), h)      # bottom-right
    ]], dtype=np.int32)
    masked_edges = region_of_interest(edges, roi_vertices)

    # 3) Hough transform for line segments
    lines = cv2.HoughLinesP(masked_edges, rho=1, theta=np.pi/180, threshold=40,
                            minLineLength=25, maxLineGap=100)

    if lines is not None:
        lines = lines[:,0,:]  # Nx4
        averaged = average_slope_intercept(lines, frame.shape)
    else:
        averaged = None

    # 4) Create an overlay
    overlay = frame.copy()
    if averaged is not None:
        overlay = draw_lines(overlay, averaged, color=(0, 255, 0), thickness=10)

    # 5) (Optional) draw ROI for debugging
    dbg = frame.copy()
    cv2.polylines(dbg, roi_vertices, isClosed=True, color=(255,0,0), thickness=2)
    out = cv2.addWeighted(overlay, 0.9, dbg, 0.1, 0)

    return out

def main():
    if not os.path.exists(INPUT_VIDEO):
        print("❌ Input video not found:", INPUT_VIDEO)
        sys.exit(1)

    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        print("❌ Could not open video.")
        sys.exit(1)

    # Prepare VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    os.makedirs(os.path.dirname(OUTPUT_VIDEO), exist_ok=True)
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (w, h))

    print("🚀 Processing… Press Q to quit preview window.")
    while True:
        ret, frame = cap.read()
        if not ret: break
        result = process_frame(frame)

        # Preview window (can comment out on headless runs)
        cv2.imshow("Lane Detection (Basic)", result)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        out.write(result)

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("✅ Saved:", OUTPUT_VIDEO)

if __name__ == "__main__":
    main()
