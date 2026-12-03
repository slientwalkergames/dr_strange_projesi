import locale
locale.setlocale(locale.LC_ALL, 'C')

import os
import cv2
import mediapipe as mp
import numpy as np
import math

# 1. MediaPipe Eller Modülü (Güvenli Bellek Ayarlarıyla)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    model_complexity=0,
    max_num_hands=2,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

def kalkan_animasyonu_olustur():
    boyut = 300
    merkez = (boyut // 2, boyut // 2)
    cizim = np.zeros((boyut, boyut, 3), dtype=np.uint8)
    turuncu, altin, beyaz = (15, 110, 255), (80, 210, 255), (210, 250, 255)

    for i, r in enumerate([135, 126, 100, 92, 62, 30]):
        cv2.circle(cizim, merkez, r, altin if i % 2 == 0 else turuncu, 2, cv2.LINE_AA)

    for kose, r, ofset, renk in [(4, 126, 0, altin), (4, 126, 45, altin), (3, 92, 15, beyaz), (3, 92, 75, beyaz)]:
        pts = [[int(merkez[0] + r * math.cos(math.radians(ofset + i * (360.0 / kose)))),
                int(merkez[1] + r * math.sin(math.radians(ofset + i * (360.0 / kose))))] for i in range(kose)]
        cv2.polylines(cizim, [np.array(pts, np.int32)], True, renk, 2, cv2.LINE_AA)

    glow = cv2.GaussianBlur(cizim, (13, 13), 0)
    baz = cv2.addWeighted(cizim, 1.0, glow, 1.3, 0)
    return [cv2.warpAffine(baz, cv2.getRotationMatrix2D(merkez, i * 10, 1.0), (boyut, boyut)) for i in range(36)]

KALKAN_KARELERI = kalkan_animasyonu_olustur()

def hizli_3d_kalkan_yerlestir(frame, kalkan_bgr, lm):
    h, w = frame.shape[:2]
    kw, kh = kalkan_bgr.shape[1], kalkan_bgr.shape[0]
    p0, p5, p9, p17 = [np.array([lm[i].x * w, lm[i].y * h]) for i in [0, 5, 9, 17]]
    v_dikey = p9 - p0
    avuc_boyu = np.linalg.norm(v_dikey)
    yaricap = avuc_boyu * 1.7
    eksen_y = v_dikey / (avuc_boyu + 1e-6)
    eksen_x = np.array([-eksen_y[1], eksen_y[0]])
    yatay_egim = np.clip(np.linalg.norm(p5 - p17) / (avuc_boyu * 0.9 + 1e-6), 0.35, 1.1)

    u, v = eksen_x * yaricap * yatay_egim, eksen_y * yaricap
    hedef_koseler = np.float32([p9 - u - v, p9 + u - v, p9 + u + v, p9 - u + v])
    x_min, x_max = max(0, int(np.min(hedef_koseler[:, 0]))), min(w, int(np.max(hedef_koseler[:, 0])))
    y_min, y_max = max(0, int(np.min(hedef_koseler[:, 1]))), min(h, int(np.max(hedef_koseler[:, 1])))
    if x_max <= x_min or y_max <= y_min:
        return

    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [kw, 0], [kw, kh], [0, kh]]), hedef_koseler - np.float32([x_min, y_min]))
    bukulmus = cv2.warpPerspective(kalkan_bgr, M, (x_max - x_min, y_max - y_min))
    frame[y_min:y_max, x_min:x_max] = cv2.add(frame[y_min:y_max, x_min:x_max], bukulmus)

def enerji_topu_ciz(frame, sol_el_xy, sag_el_xy, faz):
    x1, y1 = sol_el_xy
    x2, y2 = sag_el_xy
    orta_x, orta_y = int((x1 + x2) * 0.5), int((y1 + y2) * 0.5)
    eller_arasi_mesafe = math.hypot(x2 - x1, y2 - y1)
    
    if eller_arasi_mesafe < 280:
        yaricap = int(np.clip((280 - eller_arasi_mesafe) * 0.35, 15, 95))
        cv2.circle(frame, (orta_x, orta_y), yaricap + int(math.sin(faz * 0.2) * 8), (255, 100, 20), 2, cv2.LINE_AA)
        cv2.circle(frame, (orta_x, orta_y), int(yaricap * 0.7), (255, 180, 50), -1, cv2.LINE_AA)
        cv2.circle(frame, (orta_x, orta_y), int(yaricap * 0.35), (255, 255, 220), -1, cv2.LINE_AA)

# Kamera Bağlantısı
cap = None
for cam_idx in [0, 1, 2]:
    temp_cap = cv2.VideoCapture(cam_idx)
    if temp_cap.isOpened():
        cap = temp_cap
        print(f"[BAŞARILI] Kamera {cam_idx} indeksinden açıldı.")
        break
    temp_cap.release()

if cap is None or not cap.isOpened():
    raise RuntimeError("[HATA] Kamera açılamadı!")

cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'M', 'J', 'P', 'G'))
cap.set(cv2.CAP_PROP_FPS, 30)  # Stabilite için 30 FPS
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

kare_sayaci = 0

while True:
    basarili, frame = cap.read()
    if not basarili:
        print("[UYARI] Kamera karesi okunamadı, yeniden deneniyor...")
        continue

    frame = cv2.flip(frame, 1)
    yukseklik, genislik = frame.shape[:2]
    
    # RGB Dönüşümü ve Hata Yakalama
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    kare_sayaci += 1

    try:
        el_sonuclari = hands.process(rgb_frame)
    except Exception as e:
        continue

    sol_el_merkez, sag_el_merkez = None, None

    if el_sonuclari.multi_hand_landmarks:
        aktif_kalkan = KALKAN_KARELERI[kare_sayaci % len(KALKAN_KARELERI)]
        
        for idx, el in enumerate(el_sonuclari.multi_hand_landmarks):
            lm = el.landmark
            avuc_x, avuc_y = int(lm[9].x * genislik), int(lm[9].y * yukseklik)

            if idx == 0:
                sol_el_merkez = (avuc_x, avuc_y)
            else:
                sag_el_merkez = (avuc_x, avuc_y)

            if math.hypot(lm[12].x - lm[0].x, lm[12].y - lm[0].y) > math.hypot(lm[9].x - lm[0].x, lm[9].y - lm[0].y) * 1.4:
                hizli_3d_kalkan_yerlestir(frame, aktif_kalkan, lm)

    if sol_el_merkez is not None and sag_el_merkez is not None:
        enerji_topu_ciz(frame, sol_el_merkez, sag_el_merkez, kare_sayaci)

    cv2.putText(frame, "Stabil El Kalkanlari & Enerji Topu (Cikis: 'q')", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 220, 255), 2)
    cv2.imshow("Shield & Energy Studio", frame)

    if (cv2.waitKey(1) & 0xFF) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()