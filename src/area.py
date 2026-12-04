"""area.py - Converte os gaps de pixels para metros e calcula a área perdida.

Escala pixel -> metro: usa o ESPAÇAMENTO ENTRE LINHAS como referência.
    px_por_m = espacamento_linhas_px / espacamento_linhas_m
(soja ~0,45-0,50 m; milho ~0,45-0,90 m). Assume foto vista de cima.

Área de um gap  = comprimento do gap x espaçamento entre linhas.
Área cultivada  = soma (comprimento de cada linha x espaçamento entre linhas),
                  com o comprimento da linha medido da primeira à última planta.
% perdido       = área dos gaps / área cultivada.
"""
import numpy as np

from gaps import detectar_gaps, ordenar_plantas


def px_por_metro(espacamento_linhas_px, espacamento_linhas_m):
    if espacamento_linhas_px <= 0 or espacamento_linhas_m <= 0:
        raise ValueError("os espaçamentos devem ser positivos")
    return espacamento_linhas_px / espacamento_linhas_m


def comprimento_linha_px(plantas):
    """Distância entre a primeira e a última planta da linha."""
    pts = ordenar_plantas(plantas)
    if len(pts) < 2:
        return 0.0
    return float(np.hypot(*(pts[-1] - pts[0])))


def calcular_areas(gaps, linhas, espacamento_linhas_px, espacamento_linhas_m):
    """
    Adiciona "area_px" e "area_m2" a cada gap (in-place) e devolve um resumo:
        {"px_por_m", "area_gaps_m2", "area_cultivada_m2", "percentual_perdido", "n_gaps"}
    """
    ppm = px_por_metro(espacamento_linhas_px, espacamento_linhas_m)

    for g in gaps:
        g["area_px"] = g["comprimento_px"] * espacamento_linhas_px
        g["area_m2"] = g["area_px"] / ppm ** 2

    area_gaps_px = sum(g["area_px"] for g in gaps)
    area_cultivada_px = sum(comprimento_linha_px(l) for l in linhas) * espacamento_linhas_px
    percentual = 100.0 * area_gaps_px / area_cultivada_px if area_cultivada_px > 0 else 0.0

    return {
        "px_por_m": ppm,
        "area_gaps_m2": area_gaps_px / ppm ** 2,
        "area_cultivada_m2": area_cultivada_px / ppm ** 2,
        "percentual_perdido": percentual,
        "n_gaps": len(gaps),
    }


def analisar(linhas, espacamento_linhas_px, espacamento_linhas_m=0.5, fator=1.5):
    """Atalho: detecta os gaps e calcula as áreas. Retorna (gaps, resumo)."""
    gaps = detectar_gaps(linhas, fator=fator)
    resumo = calcular_areas(gaps, linhas, espacamento_linhas_px, espacamento_linhas_m)
    return gaps, resumo