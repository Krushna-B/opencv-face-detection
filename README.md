# Real-Time Face Detection with OpenCV DNN

A real-time face detection system implemented using OpenCV’s DNN module and a pretrained Caffe SSD (ResNet-10) model. The project performs live webcam inference.

---

## Overview

This project implements real-time face detection from a webcam using a deep neural network (SSD with a ResNet-10 backbone) through OpenCV’s DNN framework. The system handles frame capture, preprocessing, inference, and bounding-box rendering in a continuous video pipeline.

Primary objectives:

- Implement a complete OpenCV DNN inference workflow
- Understand and manipulate detection tensor outputs
- Optimize real-time video processing performance
- Build a clean, command-line–driven computer vision tool

---

## Features

- Live webcam face detection
- Pretrained SSD + ResNet-10 Caffe model
- Bounding box and confidence score overlay

---

## Model Details

The project uses OpenCV’s pretrained face detection model:

- Architecture: Single Shot Detector (SSD)
- Backbone: ResNet-10
- Input resolution: 300 × 300
- Framework: Caffe

Required files:

- `deploy.prototxt`
- `res10_300x300_ssd_iter_140000.caffemodel`

---

## Project Structure

```
opencv_face_detection/
├── models/
│ ├── deploy.prototxt
│ └── res10_300x300_ssd_iter_140000.caffemodel
├── src/
│ ├── face_detection.py
│ └── face_detection_via_video.py
├── README.md
└── Makefile
```

---

## Usage

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run

```bash
make run-video
```
