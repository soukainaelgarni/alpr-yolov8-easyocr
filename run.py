import argparse
import os

import cv2
import easyocr
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO


# ==============================
# PRETRAITEMENT DE LA PLAQUE
# ==============================
def pretraiter_plaque(plaque):
    plaque = cv2.resize(plaque, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    gris = cv2.cvtColor(plaque, cv2.COLOR_BGR2GRAY)
    gris = cv2.bilateralFilter(gris, 11, 17, 17)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gris = clahe.apply(gris)

    binaire = cv2.adaptiveThreshold(
        gris,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2,
    )
    return binaire


# ==============================
# CORRECTION SIMPLE OCR
# ==============================
def corriger_plaque(texte):
    texte = texte.replace(" ", "").upper().strip()

    if not texte:
        return texte

    return texte


# ==============================
# LIRE LE TEXTE DE LA PLAQUE
# ==============================
def lire_plaque(reader, plaque_brute):
    params_ocr = dict(
        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        detail=1,
        paragraph=False,
        min_size=10,
        text_threshold=0.6,
        low_text=0.3,
        link_threshold=0.4,
        width_ths=1.0,
    )

    plaque_traitee = pretraiter_plaque(plaque_brute)

    # OCR sur image prétraitée
    texte_1 = reader.readtext(plaque_traitee, **params_ocr)
    conf_1 = np.mean([t[2] for t in texte_1]) if texte_1 else 0.0

    # OCR sur image brute
    texte_2 = reader.readtext(plaque_brute, **params_ocr)
    conf_2 = np.mean([t[2] for t in texte_2]) if texte_2 else 0.0

    # On garde le meilleur résultat
    texte_final = texte_1 if conf_1 >= conf_2 else texte_2
    conf_finale = max(conf_1, conf_2)

    texte_final = sorted(texte_final, key=lambda x: x[0][0][0])
    plate_text = " ".join([t[1] for t in texte_final if t[2] > 0.3]).strip()

    if plate_text:
        plate_text = corriger_plaque(plate_text)
    else:
        plate_text = "Non lisible"

    return plate_text, conf_finale


# ==============================
# DESSINER LES RESULTATS
# ==============================
def dessiner_resultats(image, results, reader, output_path):
    meilleur_texte = "Aucune plaque détectée"
    found = False
    nb = 0

    for r in results:
        for box in r.boxes:
            nb += 1

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confiance_detect = float(box.conf[0])

            h, w = image.shape[:2]
            marge = 5

            plaque_brute = image[
                max(0, y1 - marge): min(h, y2 + marge),
                max(0, x1 - marge): min(w, x2 + marge),
            ]

            if plaque_brute.size == 0:
                continue

            plate_text, conf_ocr = lire_plaque(reader, plaque_brute)
            meilleur_texte = plate_text
            found = True

            print(f"Plaque #{nb} : {plate_text}")
            print(f"   Détection YOLO : {confiance_detect:.0%}")
            print(f"   Confiance OCR  : {conf_ocr:.0%}")

            couleur = (0, 255, 0) if conf_ocr > 0.6 else (0, 165, 255)
            cv2.rectangle(image, (x1, y1), (x2, y2), couleur, 3)
            cv2.putText(
                image,
                plate_text,
                (x1, max(0, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                couleur,
                2,
            )

    if not found:
        print("Aucune plaque détectée.")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    cv2.imwrite(output_path, image)
    print(f"Résultat sauvegardé dans : {output_path}")

    plt.figure(figsize=(12, 7))
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title(f"Résultat : {meilleur_texte}", fontsize=14, fontweight="bold")
    plt.axis("off")
    plt.show()

    return meilleur_texte


# ==============================
# ARGUMENTS
# ==============================
def parse_args():
    parser = argparse.ArgumentParser(description="Détection et lecture de plaque.")

    parser.add_argument(
        "--image",
        default="examples/exemple_1.jpg",
        help="Chemin de l'image à tester.",
    )

    parser.add_argument(
        "--model",
        default="models/best_plaques.pt",
        help="Chemin du modèle YOLO .pt.",
    )

    parser.add_argument(
        "--output",
        default="results/resultat.jpg",
        help="Nom de l'image résultat.",
    )

    return parser.parse_args()


# ==============================
# PROGRAMME PRINCIPAL
# ==============================
def main():
    args = parse_args()

    if not os.path.isfile(args.model):
        raise FileNotFoundError(f"Modèle introuvable : {args.model}")

    if not args.model.lower().endswith(".pt"):
        raise ValueError("Le modèle doit être un fichier .pt, par exemple : best_plaques.pt")

    if not os.path.isfile(args.image):
        raise FileNotFoundError(f"Image introuvable : {args.image}")

    print("Chargement du modèle YOLO...")
    model = YOLO(args.model)

    print("Chargement de EasyOCR...")
    reader = easyocr.Reader(["en"], gpu=False)

    print("Modèle chargé")
    print("EasyOCR prêt")
    print(f"Image analysée : {args.image}")

    image = cv2.imread(args.image)

    if image is None:
        raise ValueError(f"Impossible de lire l'image : {args.image}")

    results = model.predict(source=args.image, conf=0.25, verbose=False)

    meilleur_texte = dessiner_resultats(image, results, reader, args.output)

    print("\nTerminé !")
    print("=" * 40)
    print(f"Plaque lue : {meilleur_texte}")
    print("=" * 40)


if __name__ == "__main__":
    main()
