import cv2 as cv
import mediapipe as mp
import numpy as np

# Mediapipe hands setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# Webcam
cap = cv.VideoCapture(0)

# Canvas to draw on
canvas = None

# Brush settings
brush_thickness = 15
eraser_thickness = 50
draw_color = (255, 0, 255)  # default pink

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv.flip(frame, 1)  # mirror effect
    if canvas is None:
        canvas = np.zeros_like(frame)

    # Detect hands
    rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            lm_list = []
            h, w, c = frame.shape
            for id, lm in enumerate(hand_landmarks.landmark):
                lm_list.append((int(lm.x * w), int(lm.y * h)))

            # Index finger tip (landmark 8) and middle finger tip (landmark 12)
            x1, y1 = lm_list[8]   # index finger
            x2, y2 = lm_list[12]  # middle finger

            # Draw landmarks
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Selection mode (both fingers up)
            if y2 < lm_list[10][1] and y1 < lm_list[6][1]:  
                cv.rectangle(frame, (x1-25, y1-25), (x1+25, y1+25), draw_color, cv.FILLED)

                # Choose color based on x position
                if x1 < 150:
                    draw_color = (255, 0, 255)  # Pink
                elif 150 < x1 < 300:
                    draw_color = (255, 0, 0)    # Blue
                elif 300 < x1 < 450:
                    draw_color = (0, 255, 0)    # Green
                elif 450 < x1 < 600:
                    draw_color = (0, 0, 0)      # Eraser

            # Drawing mode (only index finger up)
            elif y1 < lm_list[6][1] and y2 > lm_list[10][1]:
                cv.circle(frame, (x1, y1), 10, draw_color, cv.FILLED)

                if draw_color == (0, 0, 0):
                    cv.circle(canvas, (x1, y1), eraser_thickness, draw_color, cv.FILLED)
                else:
                    cv.circle(canvas, (x1, y1), brush_thickness, draw_color, cv.FILLED)

    # Merge canvas with webcam feed
    gray_canvas = cv.cvtColor(canvas, cv.COLOR_BGR2GRAY)
    _, mask = cv.threshold(gray_canvas, 20, 255, cv.THRESH_BINARY)
    mask_inv = cv.bitwise_not(mask)
    frame_bg = cv.bitwise_and(frame, frame, mask=mask_inv)
    canvas_fg = cv.bitwise_and(canvas, canvas, mask=mask)
    frame = cv.add(frame_bg, canvas_fg)

    # Display color options bar
    cv.rectangle(frame, (0,0), (150,50), (255,0,255), cv.FILLED)
    cv.rectangle(frame, (150,0), (300,50), (255,0,0), cv.FILLED)
    cv.rectangle(frame, (300,0), (450,50), (0,255,0), cv.FILLED)
    cv.rectangle(frame, (450,0), (600,50), (0,0,0), cv.FILLED)

    cv.imshow("Virtual Painter", frame)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()
