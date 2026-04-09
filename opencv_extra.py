import cv2
import numpy as np

# Load marker image
marker = cv2.imread("images/variant-3.jpeg")

if marker is None:
    print("Could not load image")
    exit()

# Load fly image
fly = cv2.imread("images/fly64.png")

if fly is None:
    print("Could not load image")
    exit()

# Convert marker to grayscale for detection
marker_gray = cv2.cvtColor(marker, cv2.COLOR_BGR2GRAY)

# Create ORB detector
orb = cv2.ORB_create()

# Find keypoints and descriptors on marker
kp1, des1 = orb.detectAndCompute(marker_gray, None)

if des1 is None:
    print("Could not find keypoints on marker")
    exit()

# Create matcher
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

# Open camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open camera")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        print("Could not get frame from camera")
        break

    h_frame, w_frame = frame.shape[:2]

    # Convert current frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Find keypoints and descriptors in frame
    kp2, des2 = orb.detectAndCompute(gray, None)

    if des2 is not None:
        matches = bf.match(des1, des2)
        matches = sorted(matches, key=lambda x: x.distance)

        good = matches[:40]

        if len(good) > 10:
            src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

            matrix, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

            if matrix is not None:
                h_marker, w_marker = marker_gray.shape

                pts = np.float32([
                    [0, 0],
                    [w_marker, 0],
                    [w_marker, h_marker],
                    [0, h_marker]
                ]).reshape(-1, 1, 2)

                dst = cv2.perspectiveTransform(pts, matrix)

                # Draw marker border
                cv2.polylines(frame, [np.int32(dst)], True, (0, 255, 0), 3)

                # Find center of marker
                corners = dst.reshape(4, 2)
                center_x = int(np.mean(corners[:, 0]))
                center_y = int(np.mean(corners[:, 1]))

                # Draw center point
                cv2.circle(frame, (center_x, center_y), 5, (255, 0, 0), -1)

                # Show coordinates
                text_coords = f"Marker coordinates: ({center_x}, {center_y})"
                cv2.putText(frame, text_coords, (20, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                # Overlay fly image so its center matches marker center
                fh, fw = fly.shape[:2]

                x_start = center_x - fw // 2
                y_start = center_y - fh // 2
                x_end = x_start + fw
                y_end = y_start + fh

                # Check boundaries
                if x_start >= 0 and y_start >= 0 and x_end <= w_frame and y_end <= h_frame:
                    frame[y_start:y_end, x_start:x_end] = fly

    cv2.imshow("Extra task", frame)

    key = cv2.waitKey(1)
    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()