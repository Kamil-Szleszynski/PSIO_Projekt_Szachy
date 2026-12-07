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

def znajdz_szachownice(klatka):
    hsv = cv2.cvtColor(klatka, cv2.COLOR_BGR2HSV)
    cv2.imshow("Obraz HSV", cv2.resize(hsv, (800, 450)))
    nasycenie = hsv[:, :, 1]
    rozmyte = cv2.GaussianBlur(nasycenie, (9, 9), 0)
    _, maska = cv2.threshold(rozmyte, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    maska = cv2.morphologyEx(maska, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    maska = cv2.erode(maska, np.ones((15, 15), np.uint8))
    kontury, _ = cv2.findContours(maska, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    najwiekszy = max(kontury, key=cv2.contourArea)
    otoczka = cv2.convexHull(najwiekszy)
    obwod = cv2.arcLength(otoczka, True)
    rogi = cv2.approxPolyDP(otoczka, 0.03 * obwod, True)
    if len(rogi) != 4:
        return klatka, None, maska
    wynik = klatka.copy()
    cv2.drawContours(wynik, [rogi], -1, (0, 255, 0), 4)
    rozmiar = 800
    src = ustaw_rogi(rogi.reshape(4, 2))
    dst = np.array([[0, 0], [rozmiar, 0], [rozmiar, rozmiar], [0, rozmiar]], dtype="float32")
    macierz = cv2.getPerspectiveTransform(src, dst)
    wyprostowana = cv2.warpPerspective(klatka, macierz, (rozmiar, rozmiar))
    margines = int(rozmiar * 0.082)
    krok = (rozmiar - 2 * margines) / 8.0
    for i in range(9):
        poz = int(margines + i * krok)
        cv2.line(wyprostowana, (margines, poz), (rozmiar - margines, poz), (0, 0, 255), 2)
        cv2.line(wyprostowana, (poz, margines), (poz, rozmiar - margines), (0, 0, 255), 2)
    return wynik, wyprostowana, maska
film = cv2.VideoCapture('video.mp4')
ok, klatka = film.read()
film.release()

if ok:
    obraz_z_ramka, siatka, maska = znajdz_szachownice(klatka)
    podglad_maski = cv2.resize(maska, (800, 450))
    podglad_ramki = cv2.resize(obraz_z_ramka, (800, 450))
    cv2.imshow("1. Maska Otsu + Morfologia", podglad_maski)
    cv2.imshow("2. Wykryta szachownica", podglad_ramki)
    if siatka is not None:
        cv2.imshow("3. Siatka 8x8", siatka)
    cv2.waitKey(0)
    cv2.destroyAllWindows()