"""
utils.py - Funções reutilizáveis do AgroGap.

Usadas por segmentacao.py, linhas.py, gaps.py e area.py.
"""

import os

import cv2
import matplotlib.pyplot as plt


def garantir_pasta(caminho_pasta):
    """Cria a pasta (e subpastas) se ainda não existir."""
    os.makedirs(caminho_pasta, exist_ok=True)


def redimensionar_imagem(img, largura_max=1600):
    """
    Reduz a imagem mantendo a proporção se a largura passar de `largura_max`.
    Imagens menores não são alteradas (nunca amplia).

    Retorna (img_redimensionada, fator_escala). O fator é útil para converter
    coordenadas de volta para a imagem original: x_original = x / fator.
    """
    altura, largura = img.shape[:2]
    if largura <= largura_max:
        return img, 1.0

    fator = largura_max / largura
    nova_dim = (largura_max, int(altura * fator))
    # INTER_AREA é a interpolação recomendada para reduzir imagens
    return cv2.resize(img, nova_dim, interpolation=cv2.INTER_AREA), fator


def bgr_para_rgb(img):
    """O OpenCV lê em BGR; o matplotlib espera RGB. Converte imagens coloridas."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def salvar_imagem(img, caminho):
    """Salva uma imagem (cria a pasta de destino se necessário)."""
    pasta = os.path.dirname(caminho)
    if pasta:
        garantir_pasta(pasta)
    cv2.imwrite(caminho, img)


def plotar_paineis(imagens, titulos, caminho_saida=None, mostrar=True, colunas=None):
    """
    Mostra várias imagens lado a lado numa figura (para depuração/relatório).

    imagens: lista de imagens (BGR colorida ou 1 canal, uint8)
    titulos: lista de títulos, um por imagem
    caminho_saida: se informado, salva a figura nesse caminho (ex.: resultados/painel.png)
    mostrar: se True, abre a janela do matplotlib
    colunas: quantas colunas usar (padrão: todas na mesma linha)
    """
    n = len(imagens)
    colunas = colunas or n
    linhas = (n + colunas - 1) // colunas

    fig, eixos = plt.subplots(linhas, colunas, figsize=(5 * colunas, 5 * linhas))
    eixos = [eixos] if n == 1 else eixos.ravel()

    for eixo, img, titulo in zip(eixos, imagens, titulos):
        if img.ndim == 3:
            eixo.imshow(bgr_para_rgb(img))
        else:
            eixo.imshow(img, cmap="gray")
        eixo.set_title(titulo)
        eixo.axis("off")

    # Esconde eixos sobrando, se houver
    for eixo in eixos[n:]:
        eixo.axis("off")

    plt.tight_layout()

    if caminho_saida:
        pasta = os.path.dirname(caminho_saida)
        if pasta:
            garantir_pasta(pasta)
        fig.savefig(caminho_saida, dpi=150)

    if mostrar:
        plt.show()
    plt.close(fig)