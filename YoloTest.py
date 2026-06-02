import cv2
import time
import numpy as np
import collections
from ultralytics import YOLO

def executar_contagem(video_path, device='cpu'):
    print(f"[*] Iniciando inferência utilizando: {device.upper()}")
    
    model = YOLO('yolov8x.pt')
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Erro ao abrir o vídeo: {video_path}")
        return None

    # Parâmetros da linha de contagem
    linha_y = 350
    offset = 15

    pessoas_contadas = set()
    frame_count = 0
    start_time = time.time()
    
    # --- VARIÁVEIS PARA O GRÁFICO DE FPS ---
    # Cria uma lista com limite de 100 itens para armazenar o histórico
    fps_history = collections.deque(maxlen=100) 
    prev_frame_time = time.time()

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # Captura o tempo no momento exato antes da inferência
        current_frame_time = time.time()

        results = model.track(frame, classes=[0], persist=True, device=device, verbose=False)
        annotated_frame = results[0].plot()

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()

            for box, track_id in zip(boxes, track_ids):
                x1, y1, x2, y2 = box
                cy = int((y1 + y2) / 2)

                if (linha_y - offset) < cy < (linha_y + offset):
                    pessoas_contadas.add(track_id)

        # --- CÁLCULO DO FPS EM TEMPO REAL ---
        time_diff = current_frame_time - prev_frame_time
        real_time_fps = 1 / time_diff if time_diff > 0 else 0
        prev_frame_time = current_frame_time
        fps_history.append(real_time_fps)

        # --- EXIBIÇÃO VISUAL ---
        # 1. Desenha a linha de contagem (Cor Verde)
        largura_video = annotated_frame.shape[1]
        cv2.line(annotated_frame, (0, linha_y), (largura_video, linha_y), (0, 255, 0), 2)
        
        # 2. Contador de Pessoas
        cv2.putText(annotated_frame, f"Contagem: {len(pessoas_contadas)}", (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

        # 3. Gráfico de FPS
        graph_x, graph_y = 20, 80   # Posição do gráfico na tela
        graph_w, graph_h = 200, 60  # Largura e altura do gráfico
        
        # Fundo semitransparente escuro para o gráfico
        cv2.rectangle(annotated_frame, (graph_x, graph_y), (graph_x + graph_w, graph_y + graph_h), (0, 0, 0), -1)
        
        # Texto indicando o FPS atual
        cv2.putText(annotated_frame, f"FPS: {int(real_time_fps)}", (graph_x, graph_y - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Desenhando as linhas do gráfico
        if len(fps_history) > 1:
            max_fps_history = max(max(fps_history), 1) # Evita divisão por zero
            pts = []
            
            for i, f in enumerate(fps_history):
                # Interpola a posição X e Y dentro do retângulo do gráfico
                x = graph_x + int((i / 100) * graph_w)
                y = graph_y + graph_h - int((f / max_fps_history) * graph_h)
                pts.append([x, y])
            
            # Converte a lista para o formato exigido pelo polylines e desenha a linha verde
            pts = np.array(pts, np.int32).reshape((-1, 1, 2))
            cv2.polylines(annotated_frame, [pts], isClosed=False, color=(0, 255, 0), thickness=2)

        # Exibe o resultado final
        cv2.imshow(f"Inferencia YOLOv8 - {device.upper()}", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        frame_count += 1

    end_time = time.time()
    cap.release()
    cv2.destroyAllWindows()

    total_time = end_time - start_time
    fps = frame_count / total_time if total_time > 0 else 0

    print(f"-> Concluído ({device.upper()}). Pessoas únicas: {len(pessoas_contadas)} | FPS Médio: {fps:.2f}\n")
    
    return {"device": device, "fps": fps, "tempo": total_time, "total_pessoas": len(pessoas_contadas)}

if __name__ == "__main__":
    video_teste = r"C:\Users\bielr\Downloads\PPD.mp4" 

    resultado_cpu = executar_contagem(video_teste, device='cpu')
    resultado_gpu = executar_contagem(video_teste, device='cuda') 

    if resultado_cpu and resultado_gpu:
        print("-" * 40)
        print("📊 RELATÓRIO DE DESEMPENHO: CPU vs GPU")
        print("-" * 40)
        print(f"Total de pessoas contadas: {resultado_cpu['total_pessoas']}")
        print("\n[CPU]")
        print(f"Tempo de processamento : {resultado_cpu['tempo']:.2f} segundos")
        print(f"FPS Médio              : {resultado_cpu['fps']:.2f}")
        
        print("\n[GPU]")
        print(f"Tempo de processamento : {resultado_gpu['tempo']:.2f} segundos")
        print(f"FPS Médio              : {resultado_gpu['fps']:.2f}")
        
        aceleracao = resultado_gpu['fps'] / resultado_cpu['fps']
        print("-" * 40)
        print(f"🚀 A GPU foi aproximadamente {aceleracao:.2f}x mais rápida que a CPU.")