import locale
# Türkçe I/ı harfi yüzünden oluşan C++ çökmesini engeller
locale.setlocale(locale.LC_ALL, 'C')

import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

while True:
    basarili, frame = cap.read()
    if not basarili:
        print("Kameradan görüntü alınamadı!")
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    sonuclar = hands.process(rgb_frame)

    if sonuclar.multi_hand_landmarks:
        for el_noktalari in sonuclar.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, el_noktalari, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("El Takip Testi (Cikmak icin 'q' tusuna bas)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()