import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load the Teachable Machine model
model = load_model('model.h5')

class GestureToMagicStudio:
    def __init__(self):
        self.session_reset()

    def session_reset(self):
        # Reset the session
        self.magic = None
        self.prediction = None

    def generate_magic(self, gesture):
        # Generate magic based on the gesture
        if gesture == 'wave':
            self.magic = 'Fireball'
        elif gesture == 'point':
            self.magic = 'Lightning'
        else:
            self.magic = 'Healing'

    def display_hud(self):
        # Display the HUD
        cv2.imshow('HUD', np.zeros((100, 100, 3), dtype=np.uint8))

    def prediction_panel(self, frame):
        # Make a prediction using the Teachable Machine model
        img = cv2.resize(frame, (224, 224))
        img = img / 255.0
        prediction = model.predict(np.expand_dims(img, axis=0))
        self.prediction = np.argmax(prediction)
        return self.prediction

    def run(self):
        cap = cv2.VideoCapture(0)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            prediction = self.prediction_panel(frame)
            gesture = ['wave', 'point', 'none'][prediction]
            self.generate_magic(gesture)
            self.display_hud()
            cv2.imshow('Frame', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    studio = GestureToMagicStudio()
    studio.run()