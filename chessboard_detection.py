import cv2
import numpy as np


def ustaw_rogi(punkty):
    rogi = np.zeros((4, 2), dtype="float32")
    suma = punkty.sum(axis=1)
    roznica = np.diff(punkty, axis=1)
    rogi[0] = punkty[np.argmin(suma)]      # lewy gorny
    rogi[2] = punkty[np.argmax(suma)]      # prawy dolny
    rogi[1] = punkty[np.argmin(roznica)]   # prawy gorny
    rogi[3] = punkty[np.argmax(roznica)]   # lewy dolny
    return rogi


def rozpoznaj_bierki(plansza_czysta, margines_x, margines_gora, krok_x, krok_y):
    hsv = cv2.cvtColor(plansza_czysta, cv2.COLOR_BGR2HSV)
    szary = cv2.cvtColor(plansza_czysta, cv2.COLOR_BGR2GRAY)

    rozmyty = cv2.GaussianBlur(szary, (7, 7), 0)
    gx = cv2.Sobel(rozmyty, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(rozmyty, cv2.CV_64F, 0, 1, ksize=3)
    gradient = np.hypot(gx, gy)

    cechy = [[None for _ in range(8)] for _ in range(8)]

    for w in range(8):
        for k in range(8):
            x0 = int(margines_x + k * krok_x)
            y0 = int(margines_gora + w * krok_y)
            x1 = int(margines_x + (k + 1) * krok_x)
            y1 = int(margines_gora + (w + 1) * krok_y)

            dx = int((x1 - x0) * 0.20)
            dy_gora = int((y1 - y0) * 0.22)
            dy_dol = int((y1 - y0) * 0.12)

            roi_s = hsv[y0 + dy_gora : y1 - dy_dol, x0 + dx : x1 - dx, 1]
            roi_v = hsv[y0 + dy_gora : y1 - dy_dol, x0 + dx : x1 - dx, 2]
            roi_grad = gradient[y0 + dy_gora : y1 - dy_dol, x0 + dx : x1 - dx]

            # Wycinek samego srodka bierki
            cx0, cx1 = int(x0 + (x1 - x0) * 0.32), int(x0 + (x1 - x0) * 0.68)
            cy0, cy1 = int(y0 + (y1 - y0) * 0.30), int(y0 + (y1 - y0) * 0.72)
            srodek_s = hsv[cy0:cy1, cx0:cx1, 1]

            cechy[w][k] = {
                "grad": float(np.mean(roi_grad)),
                "v_med": float(np.median(roi_v)),
                "p10_v": float(np.percentile(roi_v, 10)),
                "p25_v": float(np.percentile(roi_v, 25)),
                "p75_v": float(np.percentile(roi_v, 75)),
                "p85_v": float(np.percentile(roi_v, 85)),
                "udzial_czarnych": float(np.mean(roi_v < 65)),
                "spadek_s_w_srodku": float(np.median(roi_s) - np.median(srodek_s)),
            }

    v_parz = np.median([cechy[w][k]["v_med"] for w in range(8) for k in range(8) if (w + k) % 2 == 0])
    v_nieparz = np.median([cechy[w][k]["v_med"] for w in range(8) for k in range(8) if (w + k) % 2 == 1])
    parzyste_to_jasne = v_parz >= v_nieparz

    grad_jasne = []
    grad_ciemne = []
    for w in range(8):
        for k in range(8):
            jasne = ((w + k) % 2 == 0) if parzyste_to_jasne else ((w + k) % 2 == 1)
            cechy[w][k]["jasne_pole"] = jasne
            if jasne:
                grad_jasne.append(cechy[w][k]["grad"])
            else:
                grad_ciemne.append(cechy[w][k]["grad"])

    baza_grad_jasne = float(np.percentile(grad_jasne, 35))
    baza_grad_ciemne = float(np.percentile(grad_ciemne, 35))

    uklad_planszy = []
    for w in range(8):
        linia = []
        for k in range(8):
            c = cechy[w][k]

            if c["jasne_pole"]:
                kontrast_wewnetrzny = c["p75_v"] - c["p10_v"]
                zajete = (
                    (c["udzial_czarnych"] > 0.15)
                    or (c["grad"] > baza_grad_jasne + 5.0 and kontrast_wewnetrzny > 26.0)
                    or (kontrast_wewnetrzny > 34.0 and c["spadek_s_w_srodku"] > 8.0)
                )
            else:
                kontrast_wewnetrzny = c["p85_v"] - c["p25_v"]
                zajete = (
                    (kontrast_wewnetrzny > 32.0)
                    or (c["grad"] > baza_grad_ciemne + 5.5)
                    or (c["p25_v"] < 55.0 and c["grad"] > baza_grad_ciemne + 3.0)
                )

            if not zajete:
                stan = "."
            elif c["udzial_czarnych"] > 0.15 or c["p25_v"] < 68.0:
                stan = "C"
            else:
                stan = "B"

            linia.append(stan)
        uklad_planszy.append(linia)

    return uklad_planszy


def znajdz_szachownice(klatka):
    hsv = cv2.cvtColor(klatka, cv2.COLOR_BGR2HSV)
    cv2.imshow("Obraz HSV", cv2.resize(hsv, (800, 450)))
    nasycenie = hsv[:, :, 1]
    rozmyte = cv2.GaussianBlur(nasycenie, (9, 9), 0)
    _, maska = cv2.threshold(rozmyte, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    maska = cv2.morphologyEx(maska, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    maska = cv2.erode(maska, np.ones((15, 15), np.uint8))
    kontury, _ = cv2.findContours(maska, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not kontury:
        return klatka, None, maska, None

    najwiekszy = max(kontury, key=cv2.contourArea)
    otoczka = cv2.convexHull(najwiekszy)
    obwod = cv2.arcLength(otoczka, True)
    rogi = cv2.approxPolyDP(otoczka, 0.03 * obwod, True)
    if len(rogi) != 4:
        return klatka, None, maska, None

    wynik = klatka.copy()
    cv2.drawContours(wynik, [rogi], -1, (0, 255, 0), 4)
    rozmiar = 800
    src = ustaw_rogi(rogi.reshape(4, 2))
    dst = np.array([[0, 0], [rozmiar, 0], [rozmiar, rozmiar], [0, rozmiar]], dtype="float32")
    macierz = cv2.getPerspectiveTransform(src, dst)
    wyprostowana = cv2.warpPerspective(klatka, macierz, (rozmiar, rozmiar))

    plansza_czysta = wyprostowana.copy()

    margines_x = int(rozmiar * 0.082)
    margines_gora = int(rozmiar * 0.098)
    margines_dol = int(rozmiar * 0.065)

    krok_x = (rozmiar - 2 * margines_x) / 8.0
    krok_y = (rozmiar - margines_gora - margines_dol) / 8.0

    for i in range(9):
        px = int(margines_x + i * krok_x)
        py = int(margines_gora + i * krok_y)
        cv2.line(wyprostowana, (px, margines_gora), (px, rozmiar - margines_dol), (0, 0, 255), 2)
        cv2.line(wyprostowana, (margines_x, py), (rozmiar - margines_x, py), (0, 0, 255), 2)

    uklad = rozpoznaj_bierki(plansza_czysta, margines_x, margines_gora, krok_x, krok_y)
    return wynik, wyprostowana, maska, uklad


film = cv2.VideoCapture("video.mp4")
ok, klatka = film.read()
film.release()

if ok:
    obraz_z_ramka, siatka, maska, uklad = znajdz_szachownice(klatka)
    if uklad is not None:
        print("Wykryty uklad planszy (B = biale, C = czarne, . = puste):")
        for idx, wiersz in enumerate(uklad):
            print(f"{8 - idx} | {' '.join(wiersz)}")
        print("  +----------------")
        print("    a b c d e f g h")

    podglad_maski = cv2.resize(maska, (800, 450))
    podglad_ramki = cv2.resize(obraz_z_ramka, (800, 450))
    cv2.imshow("1. Maska Otsu + Morfologia", podglad_maski)
    cv2.imshow("2. Wykryta szachownica", podglad_ramki)
    if siatka is not None:
        cv2.imshow("3. Siatka 8x8", siatka)
    cv2.waitKey(0)
    cv2.destroyAllWindows()