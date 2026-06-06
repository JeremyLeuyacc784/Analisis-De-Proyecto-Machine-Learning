import cv2
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from matplotlib import pyplot as plt
import os
import random
# ============================================================
# VERSIÓN 2: Dataset desde disco - imagen aleatoria de prueba
# ============================================================

def extraer_caracteristicas(ruta_imagen):
    imagen = cv2.imread(ruta_imagen)
    imagen = cv2.resize(imagen, (100, 100))
    b, g, r = cv2.split(imagen)
    media_r  = np.mean(r)
    media_g  = np.mean(g)
    media_b  = np.mean(b)
    gris     = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    brillo   = np.mean(gris)
    textura  = np.std(gris)
    bordes   = cv2.Canny(gris, 50, 150)
    n_bordes = np.sum(bordes > 0)
    return [media_r, media_g, media_b, brillo, textura, n_bordes]

# Cargar dataset
X, y = [], []

for archivo in os.listdir("GATOS"):
    if archivo.endswith(".jpg") or archivo.endswith(".png"):
        X.append(extraer_caracteristicas(os.path.join("GATOS", archivo)))
        y.append(0)

for archivo in os.listdir("PERROS"):
    if archivo.endswith(".jpg") or archivo.endswith(".png"):
        X.append(extraer_caracteristicas(os.path.join("PERROS", archivo)))
        y.append(1)

X = np.array(X)
y = np.array(y)

# Entrenar modelo
modelo = KNeighborsClassifier(n_neighbors=1)
modelo.fit(X, y)

clases = {0: "gato", 1: "perro"}

# ============================================================
# Elegir UNA imagen aleatoria de GATOS y UNA de PERROS
# ============================================================
gatos  = [f for f in os.listdir("GATOS")  if f.endswith(".jpg") or f.endswith(".png")]
perros = [f for f in os.listdir("PERROS") if f.endswith(".jpg") or f.endswith(".png")]

imagen_aleatoria_gato  = os.path.join("GATOS",  random.choice(gatos))
imagen_aleatoria_perro = os.path.join("PERROS", random.choice(perros))

imagenes_prueba = [imagen_aleatoria_gato, imagen_aleatoria_perro]

print("🎲 Imágenes seleccionadas aleatoriamente:")

plt.figure(figsize=(8, 4))

for i, ruta in enumerate(imagenes_prueba):
    imagen    = cv2.imread(ruta)
    pred      = modelo.predict([extraer_caracteristicas(ruta)])
    resultado = clases[pred[0]]
    print(f"  {ruta} → clasificado como: {resultado}")

    plt.subplot(1, 2, i + 1)
    plt.imshow(cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB))
    plt.title(f"{os.path.basename(ruta)}\nClasificado como: {resultado}")
    plt.axis("off")

plt.tight_layout()
plt.show()

y_pred = modelo.predict(X)
print(f"Precisión del modelo: {accuracy_score(y, y_pred) * 100:.1f}%")