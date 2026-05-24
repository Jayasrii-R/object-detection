from ultralytics import YOLO
import cv2
import os
from datetime import datetime
from playsound import playsound
import time
ALERT_SOUND = "alert.mp3"  
DETECTIONS_FOLDER = "detections"
COOLDOWN = 5  

os.makedirs(DETECTIONS_FOLDER, exist_ok=True)
model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

last_alert = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    results = model(frame)
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]

            # If a person is detected and cooldown has passed
            if label == "person" and time.time() - last_alert > COOLDOWN:
                last_alert = time.time()

                # 1️⃣ Print alert
                print("⚠️ ALERT: Person Detected!")

                # 2️⃣ Generate timestamp
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                # 3️⃣ Overlay timestamp on frame
                cv2.putText(frame, timestamp, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                # 4️⃣ Save frame with timestamp
                filename = os.path.join(DETECTIONS_FOLDER, f"person_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg")
                cv2.imwrite(filename, frame)

                # 5️⃣ Play sound alert (optional)
                # Uncomment the line below if you have alert.mp3
                # playsound(ALERT_SOUND)
    # -----------------------------

    # Display frame
    frame = results[0].plot()
    cv2.imshow("Detection", frame)

    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()