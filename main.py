import cv2
import mediapipe as mp
from utils.feature_extractor import extrair_landmarks
from classify import classificar_gesto

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


def processar_quadro(frame, hands):
    """Desenha a mão e o número reconhecido no quadro. Devolve (número, confiança) ou None."""
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)
    if not result.multi_hand_landmarks:
        return None

    hand_landmarks = result.multi_hand_landmarks[0]
    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    numero, confianca = classificar_gesto(extrair_landmarks(hand_landmarks, frame.shape))
    texto = f"Gesto: {numero} ({confianca*100:.1f}%)"
    cv2.putText(frame, texto, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)
    return numero, confianca


def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise SystemExit("Não foi possível abrir a webcam. Verifique se ela está conectada e livre.")

    with mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7) as hands:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            processar_quadro(frame, hands)

            cv2.imshow("Detector de Números com IA", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
