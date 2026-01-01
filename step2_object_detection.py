import cv2
import numpy as np

# -----------------------------
# Load class names
# -----------------------------
with open("models/coco.names", "r") as f:
    classes = f.read().strip().split("\n")

# -----------------------------
# Load YOLOv3-tiny model
# -----------------------------
net = cv2.dnn.readNet(
    "models/yolov3-tiny.weights",
    "models/yolov3-tiny.cfg"
)

# Get output layer names (important fix)
layer_names = net.getLayerNames()
output_layers = []
for i in net.getUnconnectedOutLayers():
    output_layers.append(layer_names[int(i) - 1])

# -----------------------------
# Open webcam
# -----------------------------
cap = cv2.VideoCapture(0)

print("✅ Object Detection started. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to read from camera")
        break

    height, width, _ = frame.shape

    # -----------------------------
    # Create blob from frame
    # -----------------------------
    blob = cv2.dnn.blobFromImage(
        frame,
        scalefactor=1 / 255.0,
        size=(416, 416),
        swapRB=True,
        crop=False
    )

    net.setInput(blob)
    outputs = net.forward(output_layers)

    boxes = []
    confidences = []
    class_ids = []

    # -----------------------------
    # Process detections
    # -----------------------------
    for output in outputs:
        for detection in output:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]

            # LOWER confidence threshold (important fix)
            if confidence > 0.3:
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)

                x = int(center_x - w / 2)
                y = int(center_y - h / 2)

                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # -----------------------------
    # Remove overlapping boxes
    # -----------------------------
    indexes = cv2.dnn.NMSBoxes(
        boxes, confidences,
        score_threshold=0.3,
        nms_threshold=0.4
    )

    # -----------------------------
    # Draw bounding boxes & labels
    # -----------------------------
    if len(indexes) > 0:
        for i in indexes.flatten():
            x, y, w, h = boxes[i]
            label = classes[class_ids[i]]
            conf = confidences[i]

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                3
            )

            cv2.putText(
                frame,
                f"{label} {conf:.2f}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

    cv2.imshow("Real-Time Object Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# -----------------------------
# Cleanup
# -----------------------------
cap.release()
cv2.destroyAllWindows()
