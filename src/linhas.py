"""
linhas.py - Etapa B do AgroGap: linhas de plantio e plantas de cada linha.
 
Pipeline:
    máscara de vegetação
      -> estimar a inclinação das linhas (variância do perfil de projeção)
      -> rotacionar para alinhar as linhas na vertical
      -> perfil de projeção por coluna + picos = posição de cada linha
      -> componentes conectados = plantas, associadas à linha mais próxima
 
CONTRATO DE SAÍDA (usado pelo gaps.py), retornado por detectar_linhas():
    {
      "angulo": float,                  # graus aplicados na rotação (imagem original -> alinhada)
      "matriz_rotacao": np.ndarray 2x3, # matriz da rotação (use para voltar ao espaço original)
      "mascara_alinhada": np.ndarray,   # máscara de vegetação já alinhada (linhas verticais)
      "mascara_valida": np.ndarray,     # 255 onde há foto real (fora dos cantos pretos da rotação)
      "espacamento_linhas_px": float,   # distância mediana entre linhas, em pixels
      "linhas": [
        {
          "id": int,
          "angulo": float,              # mesmo ângulo global
          "pos_perp": float,            # posição x da linha na imagem alinhada
          "centroides": [(x, y), ...],  # plantas ordenadas ao longo da linha (y crescente)
          "areas": [float, ...],        # área em pixels de cada planta
          "intervalos": [(y_ini, y_fim), ...],  # extensão de cada planta ao longo da linha
          "fusao": [bool, ...],         # True = componente muito grande (provável planta fundida)
          "limites_y": (y_min, y_max),  # trecho da linha que está dentro da foto
        }, ...
      ]
    }
 
Todas as coordenadas do contrato estão no espaço da imagem ALINHADA. A rotação
preserva distâncias, então distâncias entre centroides valem tanto aqui quanto
na imagem original.
 
Executar a partir da raiz do projeto:
    python src/linhas.py
"""
 
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
 
from segmentacao import segmentar
from utils import plotar_paineis, redimensionar_imagem, salvar_imagem
 
 
# --------------------------------------------------------------------------- #
# Rotação
# --------------------------------------------------------------------------- #
def rotacionar_expandido(img, angulo, interpolacao=cv2.INTER_LINEAR):
    """
    Rotaciona a imagem em torno do centro, aumentando o canvas para que nenhum
    canto seja cortado (as plantas das bordas não podem ser perdidas).
 
    Retorna (imagem_rotacionada, matriz_2x3). A matriz leva pontos da imagem
    original para a rotacionada; use cv2.invertAffineTransform para o caminho inverso.
    """
    h, w = img.shape[:2]
    cx, cy = w / 2, h / 2
 
    M = cv2.getRotationMatrix2D((cx, cy), angulo, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    novo_w = int(np.ceil(h * sin + w * cos))
    novo_h = int(np.ceil(h * cos + w * sin))
 
    # Ajusta a translação para o conteúdo ficar centralizado no novo canvas
    M[0, 2] += novo_w / 2 - cx
    M[1, 2] += novo_h / 2 - cy
 
    rotacionada = cv2.warpAffine(img, M, (novo_w, novo_h), flags=interpolacao)
    return rotacionada, M
 
 
# --------------------------------------------------------------------------- #
# Passo 7: inclinação das linhas
# --------------------------------------------------------------------------- #
def _pontuacao_alinhamento(mascara_quadrada, angulo):
    """
    Rotaciona e mede a variância da soma de pixels por coluna.
    Quando as linhas estão verticais, as colunas das linhas ficam muito cheias e
    as colunas entre linhas ficam vazias -> variância máxima.
    """
    h, w = mascara_quadrada.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angulo, 1.0)
    rot = cv2.warpAffine(mascara_quadrada, M, (w, h), flags=cv2.INTER_LINEAR)
    return float(np.var(rot.sum(axis=0)))
 
 
def estimar_angulo(mascara, passo_grosso=2.0, passo_fino=0.25, largura_busca=400):
    """
    Estima o ângulo de rotação (em graus, entre -90 e 90) que deixa as linhas de
    plantio na vertical, testando vários ângulos e escolhendo o de maior
    variância do perfil de projeção.
 
    Busca em duas fases (grossa e depois fina) numa versão reduzida da máscara
    para ser rápido.
    """
    h, w = mascara.shape[:2]
    escala = min(1.0, largura_busca / w)
    pequena = cv2.resize(mascara, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    pequena = pequena.astype(np.float32) / 255.0
 
    # Canvas quadrado grande o bastante para qualquer rotação (mesmo tamanho para
    # todos os ângulos, senão a variância não seria comparável)
    ph, pw = pequena.shape
    lado = int(np.ceil(np.hypot(ph, pw)))
    quadrada = np.zeros((lado, lado), np.float32)
    y0, x0 = (lado - ph) // 2, (lado - pw) // 2
    quadrada[y0:y0 + ph, x0:x0 + pw] = pequena
 
    # Fase grossa
    angulos = np.arange(-90, 90, passo_grosso)
    notas = [_pontuacao_alinhamento(quadrada, a) for a in angulos]
    melhor = float(angulos[int(np.argmax(notas))])
 
    # Fase fina em torno do melhor ângulo
    angulos_f = np.arange(melhor - passo_grosso, melhor + passo_grosso + passo_fino, passo_fino)
    notas_f = [_pontuacao_alinhamento(quadrada, a) for a in angulos_f]
    melhor = float(angulos_f[int(np.argmax(notas_f))])
 
    # Normaliza para o intervalo (-90, 90]
    if melhor > 90:
        melhor -= 180
    elif melhor <= -90:
        melhor += 180
    return melhor
 
 
# --------------------------------------------------------------------------- #
# Passo 9: posição das linhas
# --------------------------------------------------------------------------- #
def estimar_espacamento(perfil, lag_min=5):
    """
    Estima o espaçamento aproximado entre linhas (em pixels) pela autocorrelação
    do perfil de projeção: linhas igualmente espaçadas geram picos de
    autocorrelação em múltiplos do espaçamento. Pega o primeiro pico relevante
    (evita escolher um múltiplo).
    """
    p = gaussian_filter1d(perfil.astype(float), 2)
    p = p - p.mean()
 
    ac = np.correlate(p, p, mode="full")[len(p) - 1:]
    if ac[0] <= 0:
        raise ValueError("Perfil de projeção sem variação: não há linhas detectáveis.")
    ac = ac / ac[0]
 
    picos, _ = find_peaks(ac[: len(p) // 2], prominence=0.05)
    picos = picos[picos >= lag_min]
    if len(picos) == 0:
        raise ValueError("Não foi possível estimar o espaçamento entre linhas.")
 
    alturas = ac[picos]
    relevantes = picos[alturas >= 0.5 * alturas.max()]
    return int(relevantes[0])
 
 
def localizar_linhas(mascara_alinhada, espacamento_px=None, prominencia_frac=0.08):
    """
    Acha a posição x de cada linha de plantio na máscara alinhada.
 
    Retorna (posicoes_x, espacamento_px, perfil_suavizado).
    Se espacamento_px for None, ele é estimado automaticamente.
    """
    perfil = (mascara_alinhada > 0).sum(axis=0).astype(float)
 
    if espacamento_px is None:
        espacamento_px = estimar_espacamento(perfil)
 
    sigma = max(1.5, 0.08 * espacamento_px)
    suave = gaussian_filter1d(perfil, sigma)
 
    picos, _ = find_peaks(
        suave,
        distance=max(1, int(0.6 * espacamento_px)),
        prominence=prominencia_frac * suave.max(),
    )
    if len(picos) < 2:
        raise ValueError("Menos de 2 linhas detectadas. Verifique a máscara ou os parâmetros.")
 
    espacamento_medido = float(np.median(np.diff(picos)))
    return picos.astype(float), espacamento_medido, suave
 
 
# --------------------------------------------------------------------------- #
# Passo 10: plantas por linha
# --------------------------------------------------------------------------- #
def associar_plantas(mascara_alinhada, mascara_valida, posicoes, espacamento_px,
                     tolerancia_frac=0.3, fator_fusao=2.0):
    """
    Extrai as plantas (componentes conectados) e associa cada uma à linha mais
    próxima. Descarta componentes a mais de `tolerancia_frac * espaçamento` de
    qualquer linha (provável mato ou ruído).
 
    Componentes com área > fator_fusao * mediana são marcados com fusao=True:
    plantas que se tocam viram um único componente e não são separadas aqui.
    """
    n, _, stats, centroides = cv2.connectedComponentsWithStats(mascara_alinhada, connectivity=8)
 
    tolerancia = tolerancia_frac * espacamento_px
    por_linha = [[] for _ in posicoes]
 
    for i in range(1, n):  # 0 é o fundo
        cx, cy = centroides[i]
        k = int(np.argmin(np.abs(posicoes - cx)))
        if abs(posicoes[k] - cx) > tolerancia:
            continue
        top = float(stats[i, cv2.CC_STAT_TOP])
        altura = float(stats[i, cv2.CC_STAT_HEIGHT])
        por_linha[k].append({
            "centroide": (float(cx), float(cy)),
            "area": float(stats[i, cv2.CC_STAT_AREA]),
            "intervalo": (top, top + altura),
        })
 
    todas_areas = [p["area"] for linha in por_linha for p in linha]
    mediana_area = float(np.median(todas_areas)) if todas_areas else 0.0
 
    altura_img = mascara_valida.shape[0]
    linhas = []
    for k, plantas in enumerate(por_linha):
        plantas.sort(key=lambda p: p["centroide"][1])  # ordena ao longo da linha
 
        # Refina a posição da linha pela mediana dos x das plantas associadas
        pos = float(np.median([p["centroide"][0] for p in plantas])) if plantas else float(posicoes[k])
 
        # Trecho da linha que está dentro da foto (fora dos cantos pretos da rotação)
        col = int(np.clip(round(pos), 0, mascara_valida.shape[1] - 1))
        ys = np.where(mascara_valida[:, col] > 0)[0]
        limites = (float(ys.min()), float(ys.max())) if len(ys) else (0.0, float(altura_img - 1))
 
        linhas.append({
            "id": k,
            "pos_perp": pos,
            "centroides": [p["centroide"] for p in plantas],
            "areas": [p["area"] for p in plantas],
            "intervalos": [p["intervalo"] for p in plantas],
            "fusao": [bool(mediana_area and p["area"] > fator_fusao * mediana_area) for p in plantas],
            "limites_y": limites,
        })
    return linhas
 
 
# --------------------------------------------------------------------------- #
# Função principal da etapa B
# --------------------------------------------------------------------------- #
def detectar_linhas(mascara, angulo=None, espacamento_px=None, tolerancia_frac=0.3,
                    fator_fusao=2.0, prominencia_frac=0.08):
    """
    Executa a etapa B completa e devolve o dicionário descrito no topo do arquivo.
 
    angulo / espacamento_px: se None, são estimados automaticamente. Informe-os
    manualmente caso a estimativa falhe em alguma imagem.
    """
    if angulo is None:
        angulo = estimar_angulo(mascara)
 
    # Alinha a máscara (e uma "máscara de validade" para saber onde há foto real)
    mascara_al, M = rotacionar_expandido(mascara, angulo, cv2.INTER_LINEAR)
    mascara_al = ((mascara_al > 127) * 255).astype(np.uint8)  # volta a ser binária
 
    cheia = np.full(mascara.shape[:2], 255, np.uint8)
    valida, _ = rotacionar_expandido(cheia, angulo, cv2.INTER_NEAREST)
 
    posicoes, espacamento, _ = localizar_linhas(mascara_al, espacamento_px, prominencia_frac)
    linhas = associar_plantas(mascara_al, valida, posicoes, espacamento,
                              tolerancia_frac, fator_fusao)
    for linha in linhas:
        linha["angulo"] = float(angulo)
 
    return {
        "angulo": float(angulo),
        "matriz_rotacao": M,
        "mascara_alinhada": mascara_al,
        "mascara_valida": valida,
        "espacamento_linhas_px": float(espacamento),
        "linhas": linhas,
    }
 
 
# --------------------------------------------------------------------------- #
# Passo 11: visualização
# --------------------------------------------------------------------------- #
_CORES = [(0, 0, 255), (255, 0, 0), (0, 200, 255), (255, 0, 255), (0, 200, 0), (255, 128, 0)]
 
 
def desenhar_resultado(img, resultado, espaco_original=True, numerar=True):
    """
    Desenha linhas e centroides das plantas sobre a imagem.
 
    espaco_original=True: devolve a foto original com o desenho (usa a matriz
                          inversa para voltar as coordenadas).
    espaco_original=False: devolve a foto rotacionada (alinhada) com o desenho.
    """
    M = resultado["matriz_rotacao"]
    h_al, w_al = resultado["mascara_alinhada"].shape[:2]
 
    if espaco_original:
        base = img.copy()
        T = cv2.invertAffineTransform(M)
    else:
        base = cv2.warpAffine(img, M, (w_al, h_al))
        T = None
 
    def mapear(x, y):
        if T is None:
            return int(round(x)), int(round(y))
        px, py = T @ np.array([x, y, 1.0])
        return int(round(px)), int(round(py))
 
    for linha in resultado["linhas"]:
        cor = _CORES[linha["id"] % len(_CORES)]
        y_min, y_max = linha["limites_y"]
        cv2.line(base, mapear(linha["pos_perp"], y_min), mapear(linha["pos_perp"], y_max), cor, 2)
        cv2.putText(base, f"L{linha['id']}", mapear(linha["pos_perp"], y_min + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, cor, 2)
        for j, (cx, cy) in enumerate(linha["centroides"]):
            ponto = mapear(cx, cy)
            cv2.circle(base, ponto, 4, (255, 255, 255), -1)
            cv2.circle(base, ponto, 4, cor, 1)
            if numerar:
                cv2.putText(base, str(j), (ponto[0] + 5, ponto[1] - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, cor, 1)
    return base
 
 
if __name__ == "__main__":
    # Por enquanto, escolhe-se a imagem manualmente aqui.
    imagem = "dados/foto.jpeg"
    img = cv2.imread(imagem)
 
    if img is None:
        raise FileNotFoundError(f"Não foi possível ler a imagem: {imagem}")
 
    img, _ = redimensionar_imagem(img, largura_max=1600)
 
    # Etapa A -> máscara de vegetação
    mascara = segmentar(img)
 
    # Etapa B -> linhas e plantas
    resultado = detectar_linhas(mascara)
 
    print(f"Ângulo de alinhamento: {resultado['angulo']:.2f}°")
    print(f"Espaçamento entre linhas: {resultado['espacamento_linhas_px']:.1f} px")
    print(f"Linhas detectadas: {len(resultado['linhas'])}")
    for linha in resultado["linhas"]:
        n_fusao = sum(linha["fusao"])
        print(f"  L{linha['id']}: {len(linha['centroides'])} plantas "
              f"({n_fusao} possíveis fusões), x = {linha['pos_perp']:.1f}")
 
    original_desenhada = desenhar_resultado(img, resultado, espaco_original=True)
    alinhada_desenhada = desenhar_resultado(img, resultado, espaco_original=False)
 
    plotar_paineis(
        [original_desenhada, alinhada_desenhada, resultado["mascara_alinhada"]],
        ["Linhas na imagem original", "Imagem alinhada", "Máscara alinhada"],
        caminho_saida="resultados/linhas_painel.png",
        mostrar=True,
    )
    salvar_imagem(original_desenhada, "resultados/linhas_detectadas.png")
 