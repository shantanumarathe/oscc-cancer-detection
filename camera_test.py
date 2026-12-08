import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

model = load_model("best_oscc_model.keras")

IMG_SIZE = 224

cap = cv2.VideoCapture(0)

print("Press SPACE to capture image")
print("Press Q to quit")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to access camera")
        break

    display_frame = frame.copy()

    cv2.putText(
        display_frame,
        "Press SPACE to Predict | Q to Quit",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.imshow("Oral Cancer Detection", display_frame)

    key = cv2.waitKey(1)

    if key % 256 == 32:

        img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))

        img = np.array(img, dtype=np.float32)

        img = preprocess_input(img)

        img = np.expand_dims(img, axis=0)

        prediction = model.predict(img, verbose=0)[0][0]

        print("\nRaw Prediction:", prediction)

        normal_prob = prediction * 100
        cancer_prob = (1 - prediction) * 100

        if prediction > 0.5:
            result = "NON CANCER"
            color = (0, 255, 0)

        else:
            result = "CANCER DETECTED"
            color = (0, 0, 255)

        print("\n==============================")
        print(f"Cancer Probability : {cancer_prob:.2f}%")
        print(f"Normal Probability : {normal_prob:.2f}%")
        print(f"Prediction : {result}")
        print("==============================")

        result_frame = frame.copy()

        cv2.putText(
            result_frame,
            result,
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            3
        )

        cv2.putText(
            result_frame,
            f"Cancer: {cancer_prob:.2f}%",
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        cv2.putText(
            result_frame,
            f"Normal: {normal_prob:.2f}%",
            (20, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        cv2.imshow("Prediction Result", result_frame)

    if key & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()