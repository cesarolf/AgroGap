"""
Pipeline:
    imagem BGR -> ExG (Excess Green) -> blur -> limiarização -> limpeza morfológica
    -> máscara binária (255 = planta, 0 = solo)
 
Executar a partir da raiz do projeto:
    python src/segmentacao.py
"""
 
import cv2
import numpy as np
 
from utils import plotar_paineis, redimensionar_imagem, salvar_imagem
 
 
def calcular_exg(img):
    """
    Calcula o índice Excess Green (ExG = 2g - r - b) sobre coordenadas
    cromáticas normalizadas (r, g, b divididos pela soma dos canais).
 
    A normalização reduz o efeito de variações de iluminação: o que importa é
    a proporção de verde em relação aos outros canais, não o brilho absoluto.
    Plantas ficam com valores altos; solo, com valores baixos.
 
    Retorna uma imagem uint8 (0-255) com o ExG normalizado.
    """
    img_f = img.astype(np.float32)
    b, g, r = cv2.split(img_f)  # OpenCV usa BGR
 
    soma = b + g + r
    soma[soma == 0] = 1  # evita divisão por zero em pixels totalmente pretos
 
    r_n, g_n, b_n = r / soma, g / soma, b / soma
    exg = 2 * g_n - r_n - b_n
 
    # Escala o resultado para 0-255 para poder aplicar limiarização
    exg_norm = cv2.normalize(exg, None, 0, 255, cv2.NORM_MINMAX)
    return exg_norm.astype(np.uint8)
 
 
def limiarizar(exg, metodo="otsu", kernel_blur=5, bloco_adaptativo=51, c_adaptativo=-5):
    """
    Converte o ExG em máscara binária.
 
    metodo="otsu": escolhe automaticamente o limiar global que melhor separa
                   os dois grupos (planta x solo) pelo histograma.
    metodo="adaptativo": limiar calculado por vizinhança local; pode funcionar
                   melhor com iluminação desigual, mas costuma gerar mais ruído.
 
    O blur gaussiano antes da limiarização suaviza ruído de pixel isolado.
    """
    if kernel_blur % 2 == 0:
        raise ValueError("kernel_blur deve ser ímpar")
 
    suave = cv2.GaussianBlur(exg, (kernel_blur, kernel_blur), 0)
 
    if metodo == "otsu":
        _, mascara = cv2.threshold(suave, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif metodo == "adaptativo":
        mascara = cv2.adaptiveThreshold(
            suave, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
            bloco_adaptativo, c_adaptativo,
        )
    else:
        raise ValueError("metodo deve ser 'otsu' ou 'adaptativo'")
 
    return mascara
 
 
def remover_componentes_pequenos(mascara, area_min, fracao_mediana=0.0):
    """
    Remove componentes conectados pequenos demais para serem plantas.
 
    Dois critérios:
      - absoluto: área (em pixels) menor que area_min;
      - relativo: área menor que fracao_mediana x a mediana dos componentes que
        passaram no critério absoluto. Se as plantas da foto são grandes, o
        corte sobe junto; assim "pontinhos" que sobraram da limpeza morfológica
        não viram centroides falsos. Use fracao_mediana=0 para desligar.
    """
    n, rotulos, stats, _ = cv2.connectedComponentsWithStats(mascara, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]  # o rótulo 0 é o fundo
    if len(areas) == 0:
        return mascara
 
    limite = area_min
    validos = areas >= area_min
    if fracao_mediana > 0 and validos.any():
        limite = max(area_min, fracao_mediana * float(np.median(areas[validos])))
 
    manter = np.zeros(n, dtype=bool)
    manter[1:] = areas >= limite
    return (manter[rotulos] * 255).astype(np.uint8)
 
 
def limpar_mascara(mascara, kernel_abertura=5, kernel_fechamento=5, area_min=60,
                   fracao_mediana=0.3):
    """
    Limpeza morfológica da máscara:
      - Abertura (erosão -> dilatação): remove ruídos pequenos (falsos positivos).
      - Fechamento (dilatação -> erosão): preenche buracos dentro das plantas.
      - Remoção de componentes pequenos (absoluta e relativa à mediana): elimina
        o que sobrou de ruído.
 
    Os tamanhos de kernel dependem da resolução da imagem; ajustem por teste.
    """
    k_ab = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_abertura, kernel_abertura))
    k_fe = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_fechamento, kernel_fechamento))
 
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, k_ab)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, k_fe)
    mascara = remover_componentes_pequenos(mascara, area_min, fracao_mediana)
    return mascara
 
 
def segmentar(img, metodo="otsu", kernel_abertura=5, kernel_fechamento=5, area_min=60,
              fracao_mediana=0.3, retornar_etapas=False):
    """
    Pipeline completo de segmentação.
 
    Retorna a máscara limpa (uint8, 255 = vegetação).
    Se retornar_etapas=True, retorna (mascara_limpa, exg, mascara_bruta)
    para visualização/depuração.
    """
    exg = calcular_exg(img)
    mascara_bruta = limiarizar(exg, metodo=metodo)
    mascara_limpa = limpar_mascara(mascara_bruta, kernel_abertura, kernel_fechamento,
                                   area_min, fracao_mediana)
 
    if retornar_etapas:
        return mascara_limpa, exg, mascara_bruta
    return mascara_limpa
 
 
if __name__ == "__main__":
    # Por enquanto, escolhe-se a imagem manualmente aqui.
    imagem = "dados/foto.jpeg"
    img = cv2.imread(imagem)
 
    if img is None:
        raise FileNotFoundError(f"Não foi possível ler a imagem: {imagem}")
 
    # Padroniza o tamanho para os parâmetros se comportarem de forma consistente
    img, _ = redimensionar_imagem(img, largura_max=1600)
 
    mascara, exg, mascara_bruta = segmentar(img, retornar_etapas=True)
 
    # Percentual de cobertura vegetal (útil para conferir se faz sentido)
    cobertura = 100 * np.count_nonzero(mascara) / mascara.size
    print(f"Cobertura de vegetação: {cobertura:.1f}%")
 
    # Painel de 4 imagens para conferir visualmente cada etapa
    plotar_paineis(
        [img, exg, mascara_bruta, mascara],
        ["Original", "ExG", "Máscara bruta (Otsu)", "Máscara limpa"],
        caminho_saida="resultados/segmentacao_painel.png",
        mostrar=True,
    )
    salvar_imagem(mascara, "resultados/mascara_vegetacao.png")