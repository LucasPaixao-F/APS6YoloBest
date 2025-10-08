import cv2
from ultralytics import YOLO

# --- IMPORTANTE: Carregue o seu modelo treinado ---
# Certifique-se de que o nome do arquivo corresponde ao que você baixou do Colab.
# Se ele estiver na mesma pasta do script, basta colocar o nome do arquivo.
model = YOLO('best.pt')

# Pega os nomes das classes do modelo.
# O modelo treinado já "sabe" os nomes das classes (helmet, gloves, etc.).
class_names = model.names

# Inicializa a webcam. O '0' é geralmente a câmera padrão.
cap = cv2.VideoCapture(0)

# Verifica se a webcam abriu corretamente.
if not cap.isOpened():
    print("Erro: Não foi possível abrir a webcam.")
    exit()

print("Webcam iniciada. Pressione 'q' para sair.")

# Loop principal para ler os frames da webcam.
while True:
    # Captura um frame (imagem) da webcam.
    ret, frame = cap.read()
    if not ret:
        break

    # Inverte o frame para um efeito de espelho.
    frame = cv2.flip(frame, 1)

    # --- Faz a deteção com seu modelo treinado ---
    results = model(frame, stream=True, verbose=False)

    # Processa os resultados
    for result in results:
        # Pega as caixas de detecção
        boxes = result.boxes
        for box in boxes:
            # Pega as coordenadas da caixa (x1, y1, x2, y2)
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            # Pega a confiança e a classe
            confidence = box.conf[0]
            class_id = int(box.cls[0])
            
            # Pega o nome da classe
            class_name = class_names[class_id]
            
            # Desenha o retângulo e o texto na imagem
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f'{class_name} {confidence:.2f}', (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Mostra o frame com as detecções em uma janela.
    cv2.imshow('Detector de EPI - Pressione "q" para sair', frame)

    # Condição de parada: se a tecla 'q' for pressionada, o loop termina.
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Libera a webcam e fecha todas as janelas.
cap.release()
cv2.destroyAllWindows()

print("Aplicação encerrada.")