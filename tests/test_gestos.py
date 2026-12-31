"""Testes com as amostras do repositório. Não usam a webcam."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from mediapipe.framework.formats import landmark_pb2

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
os.chdir(RAIZ)  # O modelo é carregado por caminho relativo

from classify import modelo
from main import mp_hands, processar_quadro
from utils.feature_extractor import extrair_landmarks


def ler_gesto(numero):
    dados = pd.read_csv(RAIZ / "data" / f"gesto_{numero}.csv")
    return dados.drop("label", axis=1)


def montar_mao(amostra):
    return landmark_pb2.NormalizedLandmarkList(landmark=[
        landmark_pb2.NormalizedLandmark(x=amostra[f"x{i}"], y=amostra[f"y{i}"]) for i in range(21)
    ])


def test_vetor_segue_a_ordem_do_dataset():
    amostra = ler_gesto(3).iloc[0]
    vetor = extrair_landmarks(montar_mao(amostra), (480, 640, 3))
    assert vetor == pytest.approx(amostra.tolist(), abs=1e-6)


@pytest.mark.parametrize("numero", range(6))
def test_modelo_publicado_reconhece_as_amostras(numero):
    amostras = ler_gesto(numero)
    assert (modelo.predict(amostras) == numero).mean() >= 0.95


@pytest.mark.parametrize("numero", range(6))
def test_quadro_recebe_o_numero(numero):
    mao = montar_mao(ler_gesto(numero).iloc[0])
    detector = SimpleNamespace(process=lambda _: SimpleNamespace(multi_hand_landmarks=[mao]))
    quadro = np.zeros((480, 640, 3), np.uint8)

    assert processar_quadro(quadro, detector)[0] == numero
    assert quadro.any()


def test_mediapipe_abre_e_ignora_quadro_sem_mao():
    with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:
        assert processar_quadro(np.zeros((480, 640, 3), np.uint8), hands) is None
