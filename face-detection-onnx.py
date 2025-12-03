import onnxruntime as ort
import numpy as np
import cv2
import os

# --- CONFIGURATION ---
MODEL_PATH = "model_face_v2.onnx"
IMAGE_DIR = r"C:\Users\tthaker\Downloads\alignment\original_images\face"
CONFIDENCE_THRESHOLD = 0.5

# Load ONNX model once
session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name

# Output tensor names
output_names = [x.name for x in session.get_outputs()]

def process_image(image_path):
    """Reads, preprocesses, runs inference, draws boxes, saves result."""
    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ Could not load: {image_path}")
        return

    h, w, _ = img.shape

    # Preprocess
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tensor = np.expand_dims(rgb, axis=0).astype(np.uint8)

    # Run inference
    outputs = session.run(None, {input_name: tensor})
    output_dict = dict(zip(output_names, outputs))

    boxes   = output_dict.get("detection_boxes:0")
    classes = output_dict.get("detection_classes:0")
    scores  = output_dict.get("detection_scores:0")

    if boxes is None or scores is None:
        print(f"⚠️ Missing outputs for {image_path}")
        return

    # Draw detections
    for i in range(scores.shape[1]):
        score = scores[0][i]
        if score < CONFIDENCE_THRESHOLD:
            continue

        ymin, xmin, ymax, xmax = boxes[0][i]

        left   = int(xmin * w)
        top    = int(ymin * h)
        right  = int(xmax * w)
        bottom = int(ymax * h)
        cls    = int(classes[0][i])

        cv2.rectangle(img, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(
            img,
            f"{cls}:{score:.2f}",
            (left, top - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

    # Save output
    save_path = image_path.split(".")[0] + "_ONNX.png"
    cv2.imwrite(save_path, img)
    print(f"✔ Saved: {save_path}")


# --- RUN ON DIRECTORY ---
for file in os.listdir(IMAGE_DIR):
    if file.lower().endswith((".png", ".jpg", ".jpeg")):
        full_path = os.path.join(IMAGE_DIR, file)
        process_image(full_path)

print("\n Completed batch ONNX inference.")
