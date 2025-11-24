import cv2

# Path to your video file
video_path = "/dataset/AIC_2025/original_dataset/0/videos/Videos_L24/video/L24_V033.mp4"

# Open video
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Cannot open video.")
else:
    # Get FPS
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Frames per second (FPS): {fps}")

# Release the video
cap.release()
