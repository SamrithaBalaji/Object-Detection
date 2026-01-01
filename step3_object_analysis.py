import cv2
import numpy as np
from collections import Counter

# -----------------------------
# Load class names
# -----------------------------
with open("models/coco.names", "r") as f:
    classes = f.read().strip().split("\n")

# -----------------------------
# Load YOLO model
# -----------------------------
net = cv2.dnn.readNet(
    "models/yolov3-tiny.weights",
    "models/yolov3-tiny.cfg"
)

layer_names = net.getLayerNames()
output_layers = [layer_names[int(i) - 1] for i in net.getUnconnectedOutLayers()]

# -----------------------------
# Open webcam
# -----------------------------
cap = cv2.VideoCapture(0)

print("✅ Object Detection & Analysis started. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    height, width, _ = frame.shape

    blob = cv2.dnn.blobFromImage(
        frame, 1 / 255.0, (416, 416),
        swapRB=True, crop=False
    )

    net.setInput(blob)
    outputs = net.forward(output_layers)

    boxes = []
    confidences = []
    class_ids = []

    # -----------------------------
    # COLLECT ALL DETECTIONS
    # -----------------------------
    for output in outputs:
        for detection in output:
            scores = detection[5:]
            class_id = int(np.argmax(scores))
            confidence = scores[class_id]

            if confidence > 0.3:
                cx = int(detection[0] * width)
                cy = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)

                x = int(cx - w / 2)
                y = int(cy - h / 2)

                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # -----------------------------
    # APPLY NMS (IMPORTANT FIX)
    # -----------------------------
    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.3, 0.4)

    persons = 0
    object_labels = []

    # -----------------------------
    # COUNT UNIQUE OBJECTS
    # -----------------------------
    if indexes is not None and len(indexes) > 0:
        for i in indexes.flatten():
            x, y, w, h = boxes[i]
            label = classes[class_ids[i]]

            if label == "person":
                persons += 1
            else:
                object_labels.append(label)

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )
            cv2.putText(
                frame,
                label,
                (x, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    # -----------------------------
    # ANALYSIS
    # -----------------------------
    object_counts = Counter(object_labels)
    total_objects = len(object_labels)

    cv2.putText(
        frame,
        f"Persons: {persons}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    cv2.putText(
        frame,
        f"Objects: {total_objects}",
        (10, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2
    )

    y_offset = 100
    for obj, count in object_counts.items():
        cv2.putText(
            frame,
            f"{obj}: {count}",
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )
        y_offset += 30

    cv2.imshow("Object Detection & Analysis", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
