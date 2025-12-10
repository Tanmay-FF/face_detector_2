
-----

# Face Detector 2

  

This repository provides inference scripts for a custom face-detection model built in TensorFlow. It includes standalone scripts for running inference using both the original TensorFlow `SavedModel` and its optimized ONNX version.

## Features

  * **Dual Inference Support:**
      * **TensorFlow:** Run inference directly using the standard TensorFlow `SavedModel` format (`saved_model.pb`).
      * **ONNX:** Run optimized inference using ONNX Runtime with the provided `.onnx` model.
  * **Ready-to-Use Scripts:** Includes Python scripts (`face-detection-tensorflow.py` and `face-detection-onnx.py`) to easily test detection on images.
  * **Lightweight:** Designed for straightforward implementation without complex dependencies.

## Installation

### Prerequisites

Ensure you have Python installed. You will need to install the dependencies listed in `requirements.txt`.

1.  **Clone the repository:**

    ```bash
    git clone https://github.com/Tanmay-FF/face_detector_2.git
    cd face_detector_2
    ```

2.  **Install dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

    *Typical dependencies include:*

      * `tensorflow`
      * `onnxruntime` (or `onnxruntime-gpu`)
      * `opencv-python`
      * `numpy`

## Files

  * `face-detection-tensorflow.py`: Script to run inference using the TensorFlow SavedModel.
  * `face-detection-onnx.py`: Script to run inference using the ONNX model.
  * `model_face_v2.onnx`: The trained model converted to ONNX format.
  * `saved_model.pb`: The original TensorFlow SavedModel protocol buffer.
  * `saved_inference/`: Directory containing model variables and assets.
  * `requirements.txt`: List of Python dependencies.

