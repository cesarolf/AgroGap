"""
gaps.py - Detecção de falhas de plantio (gaps) ao longo das linhas.

Entrada: `linhas`, uma lista com uma entrada por linha de plantio; cada linha é
         uma lista de centroides (x, y) das plantas, em pixels.
             linhas = [ [(x, y), (x, y), ...],    # linha 0
                        [(x, y), (x, y), ...] ]   # linha 1
         `limites` (opcional), uma entrada por linha: o início e o fim da linha
         dentro da foto, ((x, y), (x, y)). Com ele, também são detectadas as
         falhas que vão até as margens da imagem (antes da primeira planta ou
         depois da última).

Saída:   lista de gaps, cada um um dict:
             {"linha": 0, "p_ini": (x, y), "p_fim": (x, y), "comprimento_px": 75.0,
              "borda": None}          # "inicio"/"fim" quando o gap toca a margem

CRITÉRIO USADO PELO main.py: detectar_gaps_por_vazio() (mais abaixo), que mede o
espaço LIVRE entre as bordas de plantas vizinhas. detectar_gaps() é o critério
antigo, baseado na distância entre centroides, mantido para comparação.

(critério antigo) Comprimento do gap = distância - referência: cada planta vizinha já "ocupa"
metade do espaçamento normal, então só o que sobra entre elas é falha.
Nas margens vale a mesma ideia, com uma planta só: distância até a margem
menos metade do espaçamento.
"""
import numpy as np


def ordenar_plantas(plantas):
    """Ordena os centroides ao longo da direção principal da linha. Retorna array (N, 2)."""
    pts = np.array(plantas, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 2:
        return pts
    # direção principal = eixo em que os pontos mais se espalham (SVD)
    _, _, vt = np.linalg.svd(pts - pts.mean(axis=0))
    direcao = vt[0]
    return pts[np.argsort(pts @ direcao)]


def distancias_consecutivas(pts):
    """Distância entre cada planta e a próxima (N-1 valores)."""
    if len(pts) < 2:
        return np.array([])
    d = np.diff(pts, axis=0)
    return np.hypot(d[:, 0], d[:, 1])


def _gaps_de_borda(i, pts, limite, ref, fator):
    """
    Falhas entre o início/fim da linha (margens da foto) e a primeira/última planta.

    Uma planta costuma estar a no máximo ~1 espaçamento da margem (depende de
    onde a foto "cortou" a linha); por isso só é gap se a distância até a margem
    passar de (fator - 0.5) * ref, o mesmo critério dos gaps internos.
    """
    p_a = np.array(limite[0], dtype=np.float64)
    p_b = np.array(limite[1], dtype=np.float64)
    comp = np.linalg.norm(p_b - p_a)
    if comp == 0 or len(pts) == 0:
        return []

    u = (p_b - p_a) / comp                       # direção da linha, do início ao fim
    pts = pts[np.argsort(pts @ u)]               # garante a ordem início -> fim
    limiar = (fator - 0.5) * ref

    gaps = []
    d_ini = float((pts[0] - p_a) @ u)            # margem inicial -> primeira planta
    if d_ini > limiar:
        fim = pts[0] - u * ref / 2
        gaps.append({
            "linha": i,
            "p_ini": (float(p_a[0]), float(p_a[1])),
            "p_fim": (float(fim[0]), float(fim[1])),
            "comprimento_px": d_ini - ref / 2,
            "borda": "inicio",
        })

    d_fim = float((p_b - pts[-1]) @ u)           # última planta -> margem final
    if d_fim > limiar:
        ini = pts[-1] + u * ref / 2
        gaps.append({
            "linha": i,
            "p_ini": (float(ini[0]), float(ini[1])),
            "p_fim": (float(p_b[0]), float(p_b[1])),
            "comprimento_px": d_fim - ref / 2,
            "borda": "fim",
        })
    return gaps


def detectar_gaps(linhas, fator=1.5, min_plantas=4, limites=None):
    """
    Detecta gaps em todas as linhas.

    fator       : é gap se a distância entre plantas > fator * espaçamento mediano.
    min_plantas : linhas com menos plantas que isso usam a mediana global
                  (de todas as linhas), pois a da própria linha seria pouco confiável.
    limites     : opcional; lista com ((x, y) início, (x, y) fim) de cada linha na
                  foto. Se informado, detecta também os gaps até as margens.
    """
    ordenadas = [ordenar_plantas(l) for l in linhas]
    dists = [distancias_consecutivas(p) for p in ordenadas]

    todas = [d for d in dists if len(d)]
    mediana_global = float(np.median(np.concatenate(todas))) if todas else None

    gaps = []
    for i, (pts, d) in enumerate(zip(ordenadas, dists)):
        ref = float(np.median(d)) if len(pts) >= min_plantas else mediana_global
        if ref is None or ref <= 0:
            continue

        for j, dist in enumerate(d):
            if dist > fator * ref:
                u = (pts[j + 1] - pts[j]) / dist          # vetor unitário ao longo da linha
                ini = pts[j] + u * ref / 2                # onde a falha começa
                fim = pts[j + 1] - u * ref / 2            # onde termina
                gaps.append({
                    "linha": i,
                    "p_ini": (float(ini[0]), float(ini[1])),
                    "p_fim": (float(fim[0]), float(fim[1])),
                    "comprimento_px": float(dist - ref),
                    "borda": None,
                })

        if limites is not None:
            gaps.extend(_gaps_de_borda(i, pts, limites[i], ref, fator))
    return gaps


def largura_tipica_planta(linhas):
    """Largura mediana das plantas (px, ao longo da linha), de todas as linhas. None se não há plantas."""
    larguras = [fim - ini for l in linhas for ini, fim in l["intervalos"]]
    return float(np.median(larguras)) if larguras else None


def detectar_gaps_por_vazio(linhas, k_vazio=2.0, largura_ref=None):
    """
    Detecta gaps medindo o espaço LIVRE entre as bordas de plantas vizinhas
    (e entre a margem da foto e a primeira/última planta).

    Por que não pela distância entre centroides: plantas que nascem em pares ou
    grupos (distância de ~1 largura de planta) puxam a mediana para baixo e
    escondem as falhas reais. O espaço livre entre as bordas não sofre disso.

    linhas     : lista de dicts de linhas.detectar_linhas()["linhas"]; usa
                 "pos_perp", "intervalos" (início/fim de cada planta ao longo da
                 linha) e "limites_y" (início/fim da linha dentro da foto).
                 As linhas estão verticais (imagem alinhada).
    k_vazio    : é gap se o espaço livre >= k_vazio x largura típica da planta.
                 2.0 = cabem ao menos ~2 plantas. Menor = mais sensível.
    largura_ref: largura típica da planta em px; None = mediana de todas as plantas.

    Cada gap devolvido tem:
      p_ini, p_fim    : o trecho livre inteiro (é o que se desenha na foto);
      comprimento_px  : comprimento usado no cálculo de ÁREA = trecho livre menos
                        o vazio "normal" entre plantas vizinhas (mediana dos
                        vazios que não são gap). Sem isso, um gap de uma planta
                        faltando contaria também o espaço natural ao lado dela.
                        Nas margens desconta metade, pois só há vizinho de um lado.
    """
    if largura_ref is None:
        largura_ref = largura_tipica_planta(linhas)
    if largura_ref is None:
        return []
    limiar = k_vazio * largura_ref

    # 1) todos os vazios: (linha, inicio, fim, borda)
    vazios = []
    for i, l in enumerate(linhas):
        if not l["intervalos"]:
            continue
        y_min, y_max = l["limites_y"]
        fim_anterior = None
        for ini, fim in sorted(l["intervalos"]):
            if fim_anterior is None:
                vazios.append((i, y_min, ini, "inicio"))
                fim_anterior = fim
            else:
                vazios.append((i, fim_anterior, ini, None))
                fim_anterior = max(fim_anterior, fim)
        vazios.append((i, fim_anterior, y_max, "fim"))

    # 2) vazio "normal" entre plantas vizinhas = mediana dos vazios internos que não são gap
    normais = [fim - ini for _, ini, fim, borda in vazios
               if borda is None and 0 <= fim - ini < limiar]
    vazio_normal = float(np.median(normais)) if normais else 0.0

    # 3) gaps
    gaps = []
    for i, ini, fim, borda in vazios:
        comp = fim - ini
        if comp < limiar:
            continue
        x = float(linhas[i]["pos_perp"])
        desconto = vazio_normal if borda is None else vazio_normal / 2
        gaps.append({"linha": i, "p_ini": (x, float(ini)), "p_fim": (x, float(fim)),
                     "comprimento_px": float(max(0.0, comp - desconto)), "borda": borda})
    return gaps


if __name__ == "__main__":
    # Exemplo com dados inventados: 3 linhas verticais, plantas a cada 25 px
    linhas = [[(40 + 60 * k, 20 + 25 * j) for j in range(30)] for k in range(3)]
    del linhas[0][5:8]     # remove 3 plantas seguidas da linha 0 -> gap de 75 px
    del linhas[2][10]      # remove 1 planta da linha 2          -> gap de 25 px
    del linhas[1][-6:]     # linha 1 sem as últimas 6 plantas    -> gap na margem final

    limites = [((40 + 60 * k, 0), (40 + 60 * k, 770)) for k in range(3)]
    for g in detectar_gaps(linhas, limites=limites):
        print(f"linha {g['linha']}: {g['comprimento_px']:.1f} px  "
              f"{g['p_ini']} -> {g['p_fim']}  borda={g['borda']}")