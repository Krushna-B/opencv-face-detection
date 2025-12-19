import numpy as np
import argparse
import cv2

# Argument parser
ap = argparse.ArgumentParser()
ap.add_argument("-i", "--image", required=True, help="Path to image")
ap.add_argument(
    "-p", "--prototxt", required=True, help="path to Caffe 'deploy' prototxt file"
)
ap.add_argument("-m", "--model", required=True, help="path to Caffe pre-tained model")
args = vars(ap.parse_args())


print(f"Loading model...")
net = cv2.dnn.readNetFromCaffe(args["prototxt"], args["model"])


# Loading image in opencv
image = cv2.imread(args["image"])
if image is None:
    raise FileNotFoundError(f"Could not read image at path: {args['image']}")
# Tuple w/ image dimensions
(h, w) = image.shape[:2]
blob = cv2.dnn.blobFromImage(
    (cv2.resize(image, (300, 300))), 1.0, (300, 300), (104.0, 177.0, 123.0)
)

# Detection
print(f"Computing object detection...")
net.setInput(blob)
# Forward prop through model
detections = net.forward()


# Draw boxes around detectionw
for i in range(0, detections.shape[2]):
    confidence = detections[0, 0, i, 2]

    if confidence > 0.5:
        # Coords for bouding box
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")

        text = "{:.2f}%".format(confidence * 100)
        y = startY - 10 if startY - 10 > 10 else startY + 10
        cv2.rectangle(image, (startX, startY), (endX, endY), (0, 0, 255), 2)
        cv2.putText(
            image,
            text,
            (startY, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )


cv2.imshow("Output", image)
cv2.waitKey(0)
