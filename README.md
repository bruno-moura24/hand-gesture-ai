# Hand Gesture AI

[![Testes](https://github.com/bruno-moura24/hand-gesture-ai/actions/workflows/testes.yml/badge.svg)](https://github.com/bruno-moura24/hand-gesture-ai/actions/workflows/testes.yml)

Reconhece, pela webcam, os números de 0 a 5 mostrados com a mão.

![Seis mãos desenhadas com pontos e linhas, uma para cada número de 0 a 5](docs/gestos.svg)

_Primeira amostra de cada gesto no dataset do projeto, desenhada a partir das coordenadas gravadas._

Em vez de treinar um modelo com imagens inteiras, o projeto usa só a posição de 21 pontos da mão. O problema fica pequeno o bastante para um classificador simples, que treina em segundos.

## Como funciona

1. **Captura:** o OpenCV lê a webcam quadro a quadro.
2. **Pontos da mão:** o MediaPipe localiza 21 pontos, do punho à ponta dos dedos.
3. **Vetor:** as coordenadas `x` e `y` viram 42 números.
4. **Classificação:** um SVM, do scikit-learn, devolve o número mais provável e a confiança.
5. **Resultado:** o número aparece sobre o vídeo, em tempo real.

## Como rodar

Você precisa de Windows, uma webcam e **Python 3.10, 3.11 ou 3.12**. A versão do MediaPipe usada aqui não funciona no Python 3.13 ou superior.

```bash
git clone https://github.com/bruno-moura24/hand-gesture-ai.git
cd hand-gesture-ai

py -3.11 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

python main.py
```

Mostre a mão para a câmera. Para sair, pressione `q`.

## Treinar com os seus gestos

```bash
# Pede o número do gesto e grava os pontos a cada tecla "s"
python utils/coletar_dados.py

# Treina de novo com todos os CSVs de data/
python model/treinar_modelo.py
```

## Resultados

O dataset tem 802 amostras, entre 114 e 149 por gesto. O acerto depende de como elas são separadas:

| Separação entre treino e teste | Acerto |
|---|---|
| Aleatória, 20% para teste (a do script de treino) | 98% |
| Últimos 20% gravados de cada gesto | 79% |

A segunda linha é a mais realista. As amostras foram gravadas em sequência, então, na separação aleatória, quadros quase iguais caem no treino e no teste.

## Limites conhecidos

- A posição da mão na tela e a distância até a câmera influenciam o resultado, porque as coordenadas são relativas ao quadro.
- Reconhece uma mão por vez.
- A captura usa o DirectShow, específico do Windows.

## Estrutura

```
main.py                    reconhecimento em tempo real
classify.py                carrega o modelo e classifica
utils/coletar_dados.py     grava novas amostras
utils/feature_extractor.py transforma os pontos em vetor
model/                     modelo treinado e script de treino
data/                      amostras de cada gesto, em CSV
tests/                     testes automatizados
```

## Testes

```bash
pip install pytest
python -m pytest
```

Os testes usam as amostras do repositório e não precisam de webcam.

## Licença

[MIT](LICENSE)

---

Projeto de estudo. A [página no portfólio](https://bruno-moura24.github.io/portfolio-v2/projetos/hand-gesture-ai/) explica as decisões técnicas.
