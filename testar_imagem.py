import cv2
from ultralytics import YOLO
import sys

# --- 1. CONFIGURAÇÕES ---

# Caminho para o seu modelo treinado
MODEL_PATH = "best.pt"

# --- IMPORTANTE: Coloque o nome da sua imagem de teste aqui ---
IMAGE_PATH = "teste3.webp"

# --- 2. CARREGAR O MODELO ---
try:
    model = YOLO(MODEL_PATH)
except Exception as e:
    print(f"Erro ao carregar o modelo: {e}")
    sys.exit()

# --- 3. CARREGAR A IMAGEM ---
try:
    frame = cv2.imread(IMAGE_PATH)
    if frame is None:
        raise FileNotFoundError(
            f"Não foi possível encontrar ou carregar a imagem em: {IMAGE_PATH}"
        )
except Exception as e:
    print(e)
    sys.exit()

# --- 4. FAZER A DETECÇÃO ---
print("Analisando a imagem...")
results = model(frame)

# --- 5. MOSTRAR E SALVAR O RESULTADO ---

# O método .plot() desenha as caixas de detecção e os rótulos na imagem
annotated_frame = results[0].plot()

# Salva a imagem com as detecções em um novo arquivo
output_path = "resultado_deteccao.jpg"
cv2.imwrite(output_path, annotated_frame)
print(f"Resultado salvo em: {output_path}")

# Mostra a imagem resultante em uma janela
cv2.imshow(
    "Resultado da Detecção - Pressione qualquer tecla para sair", annotated_frame
)

# Espera indefinidamente até que uma tecla seja pressionada
cv2.waitKey(0)

# Fecha todas as janelas abertas
cv2.destroyAllWindows()

print("Análise concluída.")
