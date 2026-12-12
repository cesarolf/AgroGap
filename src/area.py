"""area.py - Converte os gaps de pixels para metros e calcula a área perdida.
 
Escala pixel -> metro: usa o ESPAÇAMENTO ENTRE LINHAS como referência.
    px_por_m = espacamento_linhas_px / espacamento_linhas_m
(soja ~0,45-0,50 m; milho ~0,45-0,90 m). Assume foto vista de cima.
 
Área de um gap  = comprimento do gap x espaçamento entre linhas.
Área cultivada  = soma (comprimento de cada linha x espaçamento entre linhas).
                  O comprimento da linha vai de margem a margem da foto (precisa
                  ser assim para o % perdido considerar também os gaps das margens).
% perdido       = área dos gaps / área cultivada.
"""
import numpy as np
 
 
def px_por_metro(espacamento_linhas_px, espacamento_linhas_m):
    if espacamento_linhas_px <= 0 or espacamento_linhas_m <= 0:
        raise ValueError("os espaçamentos devem ser positivos")
    return espacamento_linhas_px / espacamento_linhas_m
 
 
def comprimento_linha_px(limite):
    """Comprimento da linha em pixels: distância entre as margens, limite = ((x, y) início, (x, y) fim)."""
    return float(np.linalg.norm(np.array(limite[1], float) - np.array(limite[0], float)))
 
 
def calcular_areas(gaps, limites, espacamento_linhas_px, espacamento_linhas_m):
    """
    Adiciona "area_px" e "area_m2" a cada gap (in-place) e devolve um resumo:
        {"px_por_m", "area_gaps_m2", "area_cultivada_m2", "percentual_perdido", "n_gaps"}
 
    limites: início e fim de cada linha dentro da foto, ((x, y), (x, y)).
    """
    ppm = px_por_metro(espacamento_linhas_px, espacamento_linhas_m)
 
    for g in gaps:
        g["area_px"] = g["comprimento_px"] * espacamento_linhas_px
        g["area_m2"] = g["area_px"] / ppm ** 2
 
    area_gaps_px = sum(g["area_px"] for g in gaps)
    area_cultivada_px = sum(comprimento_linha_px(lim) for lim in limites) * espacamento_linhas_px
    percentual = 100.0 * area_gaps_px / area_cultivada_px if area_cultivada_px > 0 else 0.0
 
    return {
        "px_por_m": ppm,
        "area_gaps_m2": area_gaps_px / ppm ** 2,
        "area_cultivada_m2": area_cultivada_px / ppm ** 2,
        "percentual_perdido": percentual,
        "n_gaps": len(gaps),
    }
 