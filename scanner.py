import cv2
import mediapipe as mp
import numpy as np

# --- CLINIC FIXED SETTINGS ---
# Rule: Patient ko hamesha laptop se exactly 3 FEET door khada karna hai.
# Agar doori fix hai, toh ye factor hamesha accurate CM dega.
CLINIC_CALIB_FACTOR = 0.76  

# Initialize AI
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, model_complexity=1)
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

print("ORTHO-AYANTRA V4.0: CLINIC MODE ACTIVE")
print("Action: Position patient at the marked spot (3 feet from camera).")

while cap.isOpened():
    success, frame = cap.read()
    if not success: break

    # Mirror and Process
    img = cv2.flip(frame, 1)
    h, w, _ = img.shape
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = pose.process(img_rgb)

    if results.pose_landmarks:
        # Draw skeleton lines
        mp_drawing.draw_landmarks(img, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        lm = results.pose_landmarks.landmark

        # 1. PIXEL CALCULATION (Heel to Toe)
        # Point 31 (Heel) and Point 32 (Great Toe)
        p1 = np.array([lm[31].x * w, lm[31].y * h])
        p2 = np.array([lm[32].x * w, lm[32].y * h])
        pixel_dist = np.linalg.norm(p1 - p2)

        # 2. FIXED DISTANCE CONVERSION
        foot_length_cm = (pixel_dist / 10) * CLINIC_CALIB_FACTOR

        # 3. FLAT FOOT ANALYSIS
        # Ankle height vs Heel height difference
        arch_diff = abs(lm[27].y - lm[31].y)
        if arch_diff < 0.04:
            status = "FLAT FOOT"
            status_color = (0, 0, 255) # Red Alert
        else:
            status = "NORMAL ARCH"
            status_color = (0, 255, 0) # Green Healthy

        # --- CLINICAL UI DASHBOARD ---
        # Top Bar
        cv2.rectangle(img, (0, 0), (w, 100), (15, 15, 15), -1)
        cv2.putText(img, "ORTHO-AYANTRA | CLINIC TERMINAL", (20, 35), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Big Measurement Output
        cv2.putText(img, f"LENGTH: {foot_length_cm:.1f} CM", (20, 85), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3)
        
        # Diagnosis Status
        cv2.putText(img, f"DIAGNOSIS: {status}", (w-400, 65), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2)

    # Exit Instruction
    cv2.putText(img, "Press 'Q' to Close Scanner", (w-200, h-20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

    cv2.imshow("Ortho-Ayantra: Fixed Point Scanner", img)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()