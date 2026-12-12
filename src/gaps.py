"""
gaps.py - Detecção de falhas de plantio (gaps) ao longo das linhas.

Critério: mede-se o espaço LIVRE entre as bordas de plantas vizinhas da mesma
linha, e entre a margem da foto e a primeira/última planta. É gap quando esse
espaço é >= k x a largura típica de uma planta (padrão k = 2.0).

Entrada: a lista "linhas" devolvida por linhas.detectar_linhas() (usa "pos_perp",
         "intervalos" e "limites_y" de cada linha; imagem alinhada, linhas verticais).

Saída:   lista de gaps, cada um um dict:
             {"linha": 0, "p_ini": (x, y), "p_fim": (x, y), "comprimento_px": 75.0,
              "borda": None}          # "inicio"/"fim" quando o gap toca a margem
"""
import numpy as np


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
         """gaps.py - Detecção de falhas de plantio (gaps) ao longo das linhas.
 
Critério: mede-se o espaço LIVRE entre as bordas de plantas vizinhas da mesma
linha, e entre a margem da foto e a primeira/última planta. É gap quando esse
espaço é >= k x a largura típica de uma planta (padrão k = 2.0).
 
Entrada: a lista "linhas" devolvida por linhas.detectar_linhas() (usa "pos_perp",
         "intervalos" e "limites_y" de cada linha; imagem alinhada, linhas verticais).
 
Saída:   lista de gaps, cada um um dict:
             {"linha": 0, "p_ini": (x, y), "p_fim": (x, y), "comprimento_px": 75.0,
              "borda": None}          # "inicio"/"fim" quando o gap toca a margem
"""
import numpy as np
 
 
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
 
 
