import cv2

# DirectShow backend: usually opens USB webcams faster and more reliably on Windows
import sys
BACKEND = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY

found = []
for index in range(5):
    cap = cv2.VideoCapture(index, BACKEND)
    if not cap.isOpened():
        print(f"Camera {index}: not available")
        continue
    ok, frame = cap.read()
    if not ok:
        print(f"Camera {index}: opened but returned no frame (another app may be using it)")
        cap.release()
        continue
    h, w = frame.shape[:2]
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Camera {index}: working, {w}x{h}, reported fps {fps:.0f}")
    found.append(index)
    cap.release()

if not found:
    print("\nNo working cameras found. Check the camera is plugged in and no other app is using it.")

for index in found:
    print(f"\nShowing camera {index}. Press any key in the window to go to the next one.")
    cap = cv2.VideoCapture(index, BACKEND)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.putText(frame, f"Camera {index} - press any key for next", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("Camera finder", frame)
        if cv2.waitKey(1) != -1:
            break
    cap.release()
    cv2.destroyAllWindows()