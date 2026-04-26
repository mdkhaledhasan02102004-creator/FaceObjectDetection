import cv2
import os

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

if face_cascade.empty():
    print("Error: Could not load Haar Cascade face detector." )
    exit()

# Object classes for MobileNet SSD
CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
    "dog", "horse", "motorbike", "person", "pottedplant",
    "sheep", "sofa", "train", "tvmonitor"
]

# Load object detection model using file paths from the same folder as this script
try:
    base_path = os.path.dirname(os.path.abspath(__file__))

    prototxt_path = os.path.join(base_path, "MobileNetSSD_deploy.prototxt")
    model_path = os.path.join(base_path, "MobileNetSSD_deploy.caffemodel")

    net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)
except Exception as e:
    print("Error: Could not load object detection model files.")
    print("Make sure MobileNetSSD_deploy.prototxt and MobileNetSSD_deploy.caffemodel are in the same folder.")
    print("Details:", e)
    exit()

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    print("Try changing cv2.VideoCapture(0) to cv2.VideoCapture(1)")
    exit()

print("Project started successfully.")
print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Error: Could not read frame from webcam.")
        break

    h, w = frame.shape[:2]

    # ---------------- FACE DETECTION ----------------
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(30, 30)
    )

    for (x, y, fw, fh) in faces:
        cv2.rectangle(frame, (x, y), (x + fw, y + fh), (255, 0, 0), 2)
        cv2.putText(
            frame,
            "Face",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0),
            2
        )

    # ---------------- OBJECT DETECTION ----------------
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)),
        scalefactor=0.007843,
        size=(300, 300),
        mean=127.5
    )

    net.setInput(blob)
    detections = net.forward()

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]

        if confidence > 0.5:
            class_id = int(detections[0, 0, i, 1])

            if 0 <= class_id < len(CLASSES):
                label = CLASSES[class_id]

                box = detections[0, 0, i, 3:7] * [w, h, w, h]
                startX, startY, endX, endY = box.astype("int")

                # Keep coordinates inside frame
                startX = max(0, startX)
                startY = max(0, startY)
                endX = min(w - 1, endX)
                endY = min(h - 1, endY)

                cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)
                text = f"{label}: {confidence:.2f}"
                cv2.putText(
                    frame,
                    text,
                    (startX, max(startY - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

    # Show face count
    cv2.putText(
        frame,
        f"Faces: {len(faces)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    cv2.imshow("Face and Object Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()