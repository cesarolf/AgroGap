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
 
Comprimento do gap = distância - referência: cada planta vizinha já "ocupa"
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
 