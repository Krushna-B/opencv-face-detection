PY=python3
PROTOTXT=models/deploy.prototxt
MODEL=models/res10_300x300_ssd_iter_140000.caffemodel

run-video:
	$(PY) src/face_detection_via_video.py -p $(PROTOTXT) -m $(MODEL)

run-image:
	$(PY) src/face_detection.py -i sample.jpg -p $(PROTOTXT) -m $(MODEL)
