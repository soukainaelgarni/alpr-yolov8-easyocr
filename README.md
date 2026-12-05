# Reconnaissance automatique de plaques d'immatriculation (ALPR)

Détection d'une plaque d'immatriculation sur une image avec **YOLOv8**, puis lecture de son texte avec **EasyOCR** après prétraitement **OpenCV**.

Projet académique (Master Ingénierie Informatique, Université Mohammed Premier, Oujda), réalisé en binôme avec Imane Batri.

## Fonctionnement

1. **Détection** : un modèle YOLOv8n entraîné par transfert (fine-tuning) repère la plaque dans l'image.
2. **Prétraitement** (OpenCV) : recadrage de la plaque, agrandissement ×3, niveaux de gris, filtre bilatéral, égalisation adaptative du contraste (CLAHE), seuillage adaptatif.
3. **Lecture** (EasyOCR) : le texte est lu sur la plaque brute et sur la plaque prétraitée ; on garde la lecture dont la confiance moyenne est la plus élevée.
4. **Résultat** : la plaque est encadrée sur l'image, avec le texte lu (vert si la confiance OCR dépasse 0,6, orange sinon).

## Entraînement

| Élément | Valeur |
|---|---|
| Modèle de départ | YOLOv8n (poids pré-entraînés Ultralytics) |
| Dataset | « License Plate Recognition » (Roboflow, format YOLOv8), public |
| Images | 7 058 pour l'entraînement, 2 048 pour la validation |
| Paramètres | 30 époques, images de 640 px, GPU T4 sur Google Colab (environ 1,2 h) |

Résultats du meilleur modèle sur le **jeu de validation** (détection de la plaque uniquement) :

| mAP@50 | mAP@50-95 | Précision | Rappel |
|---|---|---|---|
| 0,982 | 0,70 | 0,985 | 0,963 |

Le notebook d'entraînement est dans `notebooks/entrainement_yolov8_ALPR.ipynb`. Le modèle entraîné est fourni dans `models/best_plaques.pt` ; le dataset n'est pas inclus (à télécharger depuis Roboflow).

## Installation

```bash
git clone https://github.com/soukainaelgarni/alpr-yolov8-easyocr.git
cd alpr-yolov8-easyocr
pip install -r requirements.txt
```

## Utilisation

```bash
python run.py --image examples/exemple_1.jpg
```

Options :

| Option | Défaut | Rôle |
|---|---|---|
| `--image` | `examples/exemple_1.jpg` | image à analyser |
| `--model` | `models/best_plaques.pt` | modèle YOLO `.pt` |
| `--output` | `results/resultat.jpg` | image annotée enregistrée |

Au premier lancement, EasyOCR télécharge ses modèles de lecture (connexion Internet nécessaire).

## Résultats

![Plaque détectée et lue](results/exemple_1_resultat.jpg)

## Limites

- Les métriques ci-dessus mesurent la **détection** de la plaque. La précision de la **lecture OCR** n'a pas été mesurée sur un jeu annoté.
- EasyOCR est utilisé en mode anglais avec les caractères A-Z et 0-9 : les lettres arabes ne sont pas lues.
- La lecture est sensible au flou, à l'inclinaison et aux reflets ; le système n'a pas été testé sur des plaques marocaines.
- Les scores sont mesurés sur le jeu de validation ; aucun jeu de test indépendant n'a été évalué.

## Pistes d'amélioration

- Mesurer la précision de l'OCR sur un jeu de plaques annotées.
- Entraîner ou affiner la reconnaissance des caractères pour les plaques locales.
- Traiter des vidéos avec suivi des véhicules.
- Exposer le modèle via une API REST dans un conteneur Docker.

## Technologies

Python, YOLOv8 (Ultralytics), PyTorch, OpenCV, EasyOCR, NumPy, Matplotlib, Google Colab.
