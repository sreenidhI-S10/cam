import cv2
import numpy as np
import os
from doctr.io import DocumentFile
from doctr.models import ocr_predictor
import cv2

# Debug off
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["USE_TORCH"] = "1"

print("Loading FAST Doctr model...")

# FAST MobileNet model
model = ocr_predictor(
    det_arch="db_mobilenet_v3_large",
    reco_arch="crnn_mobilenet_v3_large",
    pretrained=True
)

print("Model Loaded!")

# =============== WARM UP (THIS VERSION WORKS) ===============
# Create dummy image
dummy = np.zeros((256, 256, 3), dtype=np.uint8)

# Save it temporarily
cv2.imwrite("dummy.jpg", dummy)

# Load via filepath (your version supports ONLY this)
warm = DocumentFile.from_images(["dummy.jpg"])

# Warm-up run
model(warm)

print("Model warmed up! OCR will now be faster.")
# ============================================================

# Open Webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Press 'c' to capture OCR | Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera frame grab failed")
        break

    # Resize for speed
    small_frame = cv2.resize(frame, (900, 900))

    cv2.imshow("Webcam (Press 'c' to OCR)", small_frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    if key == ord('c'):
        print("\nRunning OCR...")

        # Convert BGR → RGB
        rgb = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Save temporary image
        cv2.imwrite("capture.jpg", small_frame)

        # Load into doctr
        doc = DocumentFile.from_images(["capture.jpg"])

        # OCR
        result = model(doc)
        text = result.render()

        print("\n========== OCR OUTPUT ==========")
        print(text)
        print("================================\n")

cap.release()
cv2.destroyAllWindows()
