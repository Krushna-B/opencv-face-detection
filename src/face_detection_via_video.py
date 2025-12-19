import numpy as np
import argparse
import cv2


# Argument parser
ap = argparse.ArgumentParser()
ap.add_argument(
    "-p", "--prototxt", required=True, help="path to Caffe 'deploy' prototxt file"
)
ap.add_argument("-m", "--model", required=True, help="path to Caffe pre-tained model")
args = vars(ap.parse_args())


print(f"Loading model...")
net = cv2.dnn.readNetFromCaffe(args["prototxt"], args["model"])


# Starting webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

print(f"Computing object detection...")
while True:
    rv, frame = cap.read()
    if not rv:
        print(f"Failed to capture frame")
        break

    # Tuple w/ image dimensions
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(
        (cv2.resize(frame, (300, 300))), 1.0, (300, 300), (104.0, 177.0, 123.0)
    )

    # Detection

    net.setInput(blob)
    # Forward prop through model
    detections = net.forward()

    # Draw boxes around detection
    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]

        if confidence > 0.5:
            # Coords for bouding box
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            text = "{:.2f}%".format(confidence * 100)
            y = startY - 10 if startY - 10 > 10 else startY + 10
            cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 255), 5)
            cv2.putText(
                frame,
                text,
                (startX, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                5,
                cv2.LINE_AA,
            )

    cv2.imshow("Webcam", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()
