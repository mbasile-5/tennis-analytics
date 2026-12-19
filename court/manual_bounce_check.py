import cv2

video_path = "dataset/videos/5.MOV"

cap = cv2.VideoCapture(video_path)

frame_num = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.putText(
        frame,
        f"Frame: {frame_num}",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    cv2.imshow("Video", frame)

    key = cv2.waitKey(0)

    if key == ord("q"):
        break

    frame_num += 1

cap.release()
cv2.destroyAllWindows()
