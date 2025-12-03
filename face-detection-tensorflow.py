import tensorflow as tf
import cv2
import numpy as np
import os

tf.compat.v1.disable_eager_execution()

# ------------------------------
# CONFIG
# ------------------------------
PB_PATH = r"saved_model.pb"
IMAGE_DIR = r"C:\Users\tthaker\Downloads\alignment\original_images\face"
CONF_THRESH = 0.5

# ------------------------------
# Load Frozen Graph
# ------------------------------
with tf.io.gfile.GFile(PB_PATH, "rb") as f:
    graph_def = tf.compat.v1.GraphDef()
    graph_def.ParseFromString(f.read())

with tf.compat.v1.Graph().as_default() as graph:
    tf.import_graph_def(graph_def, name="")

sess = tf.compat.v1.Session(graph=graph)

# correct OP names (already provided)
input_tensor      = graph.get_tensor_by_name("image_tensor:0")
detection_boxes   = graph.get_tensor_by_name("detection_boxes:0")
detection_scores  = graph.get_tensor_by_name("detection_scores:0")
detection_classes = graph.get_tensor_by_name("detection_classes:0")
num_detections    = graph.get_tensor_by_name("num_detections:0")


# ------------------------------
# Inference Function
# ------------------------------
def infer_and_save(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ Could not load: {image_path}")
        return

    h, w = img.shape[:2]

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    input_img = np.expand_dims(rgb, 0)

    boxes, scores, classes, num = sess.run(
        [
            detection_boxes,
            detection_scores,
            detection_classes,
            num_detections,
        ],
        feed_dict={input_tensor: input_img},
    )

    detections = int(num[0])

    # draw all boxes above threshold
    for i in range(detections):
        score = scores[0][i]
        if score < CONF_THRESH:
            continue

        y1, x1, y2, x2 = boxes[0][i]
        x1, y1 = int(x1 * w), int(y1 * h)
        x2, y2 = int(x2 * w), int(y2 * h)
        cls = int(classes[0][i])

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            img,
            f"{cls}:{score:.2f}",
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

    save_path = image_path.split(".")[0] + "_TF.png"
    cv2.imwrite(save_path, img)
    print(f"✔ Saved: {save_path}")


# ------------------------------
# Run on All Images in Directory
# ------------------------------
for file in os.listdir(IMAGE_DIR):
    if file.lower().endswith((".png", ".jpg", ".jpeg")):
        path = os.path.join(IMAGE_DIR, file)
        infer_and_save(path)

print("\n Completed TensorFlow Frozen Graph inference.")
