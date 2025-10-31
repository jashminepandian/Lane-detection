import cv2
import numpy as np
import os, sys

INPUT_VIDEO  = r"C:\Users\Jashmine.P\LaneDetection\videos\solidYellowLeft.mp4"
OUTPUT_VIDEO = r"C:\Users\Jashmine.P\LaneDetection\outputs\lanes_poly_out.mp4"

def perspective_warp(img):
    """Top-down bird’s-eye view transform."""
    h, w = img.shape[:2]
    src = np.float32([[0.45*w,0.63*h],[0.55*w,0.63*h],[0.95*w,h],[0.05*w,h]])
    dst = np.float32([[0.25*w,0],[0.75*w,0],[0.75*w,h],[0.25*w,h]])
    M = cv2.getPerspectiveTransform(src, dst)
    Minv = cv2.getPerspectiveTransform(dst, src)
    warped = cv2.warpPerspective(img, M, (w,h), flags=cv2.INTER_LINEAR)
    return warped, M, Minv

def preprocess(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # yellow mask
    lower_y = np.array([15,80,80]); upper_y = np.array([35,255,255])
    mask_y = cv2.inRange(hsv, lower_y, upper_y)
    # white mask
    lower_w = np.array([0,0,200]); upper_w = np.array([180,25,255])
    mask_w = cv2.inRange(hsv, lower_w, upper_w)
    mask = cv2.bitwise_or(mask_y, mask_w)
    return mask

def sliding_window(binary_warped):
    """Detect lane pixels using histogram + sliding windows + polynomial fit."""
    histogram = np.sum(binary_warped[binary_warped.shape[0]//2:,:], axis=0)
    out_img = np.dstack((binary_warped,binary_warped,binary_warped))*255
    midpoint = int(histogram.shape[0]//2)
    leftx_base = np.argmax(histogram[:midpoint])
    rightx_base = np.argmax(histogram[midpoint:]) + midpoint
    nwindows = 9; margin = 100; minpix = 50
    window_height = int(binary_warped.shape[0]//nwindows)
    nonzero = binary_warped.nonzero()
    nonzeroy, nonzerox = np.array(nonzero[0]), np.array(nonzero[1])
    leftx_current, rightx_current = leftx_base, rightx_base
    left_lane_inds, right_lane_inds = [], []

    for window in range(nwindows):
        win_y_low = binary_warped.shape[0] - (window+1)*window_height
        win_y_high = binary_warped.shape[0] - window*window_height
        win_xleft_low = leftx_current - margin; win_xleft_high = leftx_current + margin
        win_xright_low = rightx_current - margin; win_xright_high = rightx_current + margin
        cv2.rectangle(out_img,(win_xleft_low,win_y_low),
                      (win_xleft_high,win_y_high),(0,255,0), 2)
        cv2.rectangle(out_img,(win_xright_low,win_y_low),
                      (win_xright_high,win_y_high),(0,255,0), 2)
        good_left = ((nonzeroy >= win_y_low)&(nonzeroy < win_y_high)&
                     (nonzerox >= win_xleft_low)&(nonzerox < win_xleft_high)).nonzero()[0]
        good_right = ((nonzeroy >= win_y_low)&(nonzeroy < win_y_high)&
                      (nonzerox >= win_xright_low)&(nonzerox < win_xright_high)).nonzero()[0]
        left_lane_inds.append(good_left); right_lane_inds.append(good_right)
        if len(good_left)>minpix: leftx_current = int(np.mean(nonzerox[good_left]))
        if len(good_right)>minpix: rightx_current = int(np.mean(nonzerox[good_right]))

    left_lane_inds = np.concatenate(left_lane_inds)
    right_lane_inds = np.concatenate(right_lane_inds)
    leftx, lefty = nonzerox[left_lane_inds], nonzeroy[left_lane_inds]
    rightx, righty = nonzerox[right_lane_inds], nonzeroy[right_lane_inds]
    if len(leftx)==0 or len(rightx)==0:
        return None, None, None, out_img

    left_fit  = np.polyfit(lefty, leftx, 2)
    right_fit = np.polyfit(righty, rightx, 2)
    ploty = np.linspace(0, binary_warped.shape[0]-1, binary_warped.shape[0])
    left_fitx = left_fit[0]*ploty**2 + left_fit[1]*ploty + left_fit[2]
    right_fitx= right_fit[0]*ploty**2 + right_fit[1]*ploty + right_fit[2]
    return (left_fitx, right_fitx, ploty, out_img)

def draw_lane(original_img, binary_warped, left_fitx, right_fitx, ploty, Minv):
    """Overlay detected lane back onto original image."""
    warp_zero = np.zeros_like(binary_warped).astype(np.uint8)
    color_warp = np.dstack((warp_zero, warp_zero, warp_zero))
    pts_left = np.array([np.transpose(np.vstack([left_fitx, ploty]))])
    pts_right= np.array([np.flipud(np.transpose(np.vstack([right_fitx, ploty])))])
    pts = np.hstack((pts_left, pts_right))
    cv2.fillPoly(color_warp, np.int32([pts]), (0,255,0))
    newwarp = cv2.warpPerspective(color_warp, Minv, (original_img.shape[1], original_img.shape[0]))
    result = cv2.addWeighted(original_img, 1, newwarp, 0.3, 0)
    return result

def main():
    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        print("❌ Could not open video"); sys.exit(1)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    os.makedirs(os.path.dirname(OUTPUT_VIDEO), exist_ok=True)
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (w, h))
    print("🚀 Processing polynomial lane detection... Press Q to quit.")
    while True:
        ret, frame = cap.read()
        if not ret: break
        mask = preprocess(frame)
        warped, M, Minv = perspective_warp(mask)
        left_fitx, right_fitx, ploty, _ = sliding_window(warped)
        if left_fitx is None:
            out.write(frame)
            cv2.imshow("Lane Poly", frame)
        else:
            result = draw_lane(frame, warped, left_fitx, right_fitx, ploty, Minv)
            out.write(result)
            cv2.imshow("Lane Poly", result)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release(); out.release(); cv2.destroyAllWindows()
    print("✅ Saved:", OUTPUT_VIDEO)

if __name__ == "__main__":
    main()
