import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time

# Initialize MediaPipe hands module
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.75, min_tracking_confidence=0.75)
mp_drawing = mp.solutions.drawing_utils

# Define key mappings for the left hand fingers
left_hand_key_mapping = {
    mp_hands.HandLandmark.THUMB_TIP: 'ctrl',   # Left Thumb -> Control
    mp_hands.HandLandmark.INDEX_FINGER_TIP: 'shift',   # Left Index -> Shift
    mp_hands.HandLandmark.MIDDLE_FINGER_TIP: 'alt',    # Left Middle -> Alt
    mp_hands.HandLandmark.RING_FINGER_TIP: 'enter',   # Left Ring -> Enter
    mp_hands.HandLandmark.PINKY_TIP: 'backspace'   # Left Pinky -> Backspace
}

# Function to calculate the distance between two points
def distance(p1, p2):
    return np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

# Function to draw points on finger tips
def draw_finger_points(frame, hand_landmarks):
    h, w, _ = frame.shape
    for landmark in hand_landmarks.landmark:
        cx, cy = int(landmark.x * w), int(landmark.y * h)
        cv2.circle(frame, (cx, cy), 10, (0, 255, 0), -1)  # Green points

# Function to check if a finger is extended
def is_finger_extended(finger_tip, finger_base):
    return finger_tip.y < finger_base.y  # Tip is higher than the base (extended)

# Function to determine if only the thumb is extended
def is_only_thumb_extended(hand_landmarks):
    thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    thumb_base = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_CMC]

    index_base = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_MCP]
    middle_base = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
    ring_base = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_MCP]
    pinky_base = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_MCP]

    index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    middle_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    ring_tip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
    pinky_tip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]

    # Check if thumb is extended
    thumb_extended = is_finger_extended(thumb_tip, thumb_base)

    # Check if other fingers are closed
    index_closed = not is_finger_extended(index_tip, index_base)
    middle_closed = not is_finger_extended(middle_tip, middle_base)
    ring_closed = not is_finger_extended(ring_tip, ring_base)
    pinky_closed = not is_finger_extended(pinky_tip, pinky_base)

    # Return true if only the thumb is extended
    return thumb_extended and index_closed and middle_closed and ring_closed and pinky_closed

# Function to control the keyboard based on left-hand gestures
def control_keyboard(hand_landmarks):
    if hand_landmarks:
        for finger_tip, key in left_hand_key_mapping.items():
            finger_base = hand_landmarks.landmark[finger_tip - 2]  # Base of the corresponding finger
            if is_finger_extended(hand_landmarks.landmark[finger_tip], finger_base):
                if key == 'ctrl':
                    pyautogui.keyDown('ctrl')
                    print("Control key pressed")
                elif key == 'shift':
                    pyautogui.keyDown('shift')
                    print("Shift key pressed")
                elif key == 'alt':
                    pyautogui.keyDown('alt')
                    print("Alt key pressed")
                elif key == 'enter':
                    pyautogui.press('enter')
                    print("Enter key pressed")
                elif key == 'backspace':
                    pyautogui.press('backspace')
                    print("Backspace key pressed")
            else:
                if key == 'ctrl':
                    pyautogui.keyUp('ctrl')
                elif key == 'shift':
                    pyautogui.keyUp('shift')
                elif key == 'alt':
                    pyautogui.keyUp('alt')

# Function to control the mouse and scroll based on right-hand gestures
def control_mouse(hand_landmarks, prev_index_pos, click_hold_state):
    if hand_landmarks:
        # Get landmarks for fingers
        thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
        index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]

        # Get screen dimensions
        screen_width, screen_height = pyautogui.size()

        # Calculate current positions
        screen_index_x, screen_index_y = index_tip.x * screen_width, index_tip.y * screen_height

        if prev_index_pos is not None:
            # Calculate movement delta
            delta_x = screen_index_x - prev_index_pos[0]
            delta_y = screen_index_y - prev_index_pos[1]

            # Move the system cursor
            current_mouse_x, current_mouse_y = pyautogui.position()
            new_mouse_x = max(0, min(screen_width - 1, current_mouse_x + delta_x))
            new_mouse_y = max(0, min(screen_height - 1, current_mouse_y + delta_y))

            pyautogui.moveTo(new_mouse_x, new_mouse_y)

        # Left-click detection (thumb and index close together)
        thumb_index_dist = distance((thumb_tip.x * screen_width, thumb_tip.y * screen_height), 
                                     (screen_index_x, screen_index_y))
        hold_threshold = 50  # Distance threshold for holding click
        if thumb_index_dist < hold_threshold:
            if not click_hold_state['holding']:
                pyautogui.mouseDown()  # Hold left click
                click_hold_state['holding'] = True
                print("Left click hold started")
        else:
            if click_hold_state['holding']:
                pyautogui.mouseUp()  # Release left click
                click_hold_state['holding'] = False
                print("Left click hold released")

        # Scroll logic based on only the thumb being extended
        if is_only_thumb_extended(hand_landmarks):
            if thumb_tip.y < thumb_base.y:  # Thumb pointing upwards
                pyautogui.scroll(10)  # Scroll up
                print("Scroll up detected")
            elif thumb_tip.y > thumb_base.y:  # Thumb pointing downwards
                pyautogui.scroll(-10)  # Scroll down
                print("Scroll down detected")

        # Update previous index position
        return (screen_index_x, screen_index_y)

    return prev_index_pos

# Initialize OpenCV video capture with improved resolution and frame rate
cap = cv2.VideoCapture(0)

# Set optimal resolution for better tracking
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

prev_index_pos = None
click_hold_state = {'holding': False}

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        continue

    # Flip the frame horizontally to simulate a mirrored view
    frame = cv2.flip(frame, 1)

    # Convert the image to RGB
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image)

    # Draw hand landmarks and finger points
    if results.multi_hand_landmarks:
        for hand_landmarks, hand_classification in zip(results.multi_hand_landmarks, results.multi_handedness):
            hand_label = hand_classification.classification[0].label

            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            draw_finger_points(frame, hand_landmarks)

            if hand_label == 'Right':  # Right hand for mouse control
                prev_index_pos = control_mouse(hand_landmarks, prev_index_pos, click_hold_state)
            elif hand_label == 'Left':  # Left hand for keyboard control
                control_keyboard(hand_landmarks)

    # Display the frame
    cv2.imshow('Hand Gesture Control', frame)

    # Exit if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
