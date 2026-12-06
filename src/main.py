"""
main.py - Integração do AgroGap: segmentação -> linhas -> gaps -> áreas.

Uso (de qualquer pasta):
    python src/main.py                         # processa todas as imagens de dados/
    python src/main.py dados/foto.jpeg         # processa só uma imagem
    python src/main.py dados/gaps_originais    # processa uma pasta (inclusive subpastas)
    python src/main.py "dados/pasta/foto 1.png"  # nomes com espaço: use aspas
    python src/main.py --espacamento 0.45      # espaçamento REAL entre linhas (m)
    python src/main.py --k-vazio 1.5           # mais sensível a falhas (padrão: 2.0)
    python src/main.py --mostrar               # abre uma janela com o painel de cada imagem
    python src/main.py --abertura 7            # limpeza mais forte (kernel da abertura, ímpar)

Saídas em resultados/:
    <nome>_gaps.png    foto original com os gaps como linhas vermelhas; o resumo
                       fica numa faixa BRANCA abaixo da foto (a foto fica limpa)
    <nome>_painel.png  painel com as etapas (linhas, máscara, resultado)
    resumo.csv         uma linha por imagem, com as métricas (tabela do vídeo/README)
O resumo também é impresso no terminal.

A função processar(img, ...) pode ser reutilizada pela interface (Streamlit etc.).
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from area import calcular_areas
from gaps import detectar_gaps_por_vazio, largura_tipica_planta
from linhas import desenhar_resultado, detectar_linhas
from segmentacao import segmentar
from utils import plotar_paineis, redimensionar_imagem, salvar_imagem

RAIZ = Path(__file__).resolve().parent.parent
PASTA_DADOS = RAIZ / "dados"
PASTA_RESULTADOS = RAIZ / "resultados"
EXTENSOES = {".jpg", ".jpeg", ".png"}


# --------------------------------------------------------------------------- #
# Visualização do resultado final
# --------------------------------------------------------------------------- #
def desenhar_gaps(img, res_linhas, gaps, espessura=None, mostrar_plantas=False):
    """
    Desenha cada gap como uma LINHA VERMELHA sobre a linha de plantio, na foto
    original. As coordenadas dos gaps estão no espaço alinhado, então voltam
    para a foto original pela matriz inversa da rotação.
    """
    Minv = cv2.invertAffineTransform(res_linhas["matriz_rotacao"])

    def para_original(p):
        x, y = Minv @ np.array([p[0], p[1], 1.0])
        return int(round(x)), int(round(y))

    saida = img.copy()
    espessura = espessura or max(3, int(round(img.shape[1] / 400)))

    if mostrar_plantas:
        for linha in res_linhas["linhas"]:
            for cx, cy in linha["centroides"]:
                cv2.circle(saida, para_original((cx, cy)), 4, (0, 255, 0), -1)

    for g in gaps:
        cv2.line(saida, para_original(g["p_ini"]), para_original(g["p_fim"]),
                 (0, 0, 255), espessura, cv2.LINE_AA)
    return saida


def adicionar_rodape(img, textos):
    """Acrescenta uma faixa branca com texto ABAIXO da imagem (não cobre a foto)."""
    tam = max(16, img.shape[1] // 55)
    fonte = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), tam)
    altura_linha = int(tam * 1.5)
    faixa = Image.new("RGB", (img.shape[1], altura_linha * len(textos) + tam), (255, 255, 255))
    desenho = ImageDraw.Draw(faixa)
    for i, t in enumerate(textos):
        desenho.text((tam, tam // 2 + i * altura_linha), t, fill=(0, 0, 0), font=fonte)
    faixa_bgr = cv2.cvtColor(np.array(faixa), cv2.COLOR_RGB2BGR)
    return np.vstack([img, faixa_bgr])


def textos_resumo(resumo):
    """Linhas de texto do resumo (usadas no rodapé da imagem e no terminal)."""
    return [
        f"Gaps: {resumo['n_gaps']}   |   Linhas: {resumo['n_linhas']}   |   "
        f"Plantas: {resumo['n_plantas']}",
        f"Área perdida: {resumo['area_gaps_m2']:.2f} m²  ({resumo['percentual_perdido']:.1f}% "
        f"da área cultivada de {resumo['area_cultivada_m2']:.2f} m²)",
    ]


# --------------------------------------------------------------------------- #
# Pipeline completo
# --------------------------------------------------------------------------- #
def processar(img, espacamento_m=0.5, k_vazio=2.0, largura_max=1600, params_seg=None):
    """
    Executa todo o pipeline numa imagem BGR (já lida com cv2.imread).

    espacamento_m: espaçamento real entre linhas da cultura, em metros
                   (soja ~0,45-0,50; milho ~0,45-0,90). Define a escala px -> m.
    k_vazio:       é gap se o espaço livre entre plantas >= k_vazio x largura
                   típica da planta (menor = mais sensível).
    params_seg:    dict opcional com parâmetros de segmentar() (kernel_abertura,
                   area_min, fracao_mediana...).

    Retorna um dict com: img, exg, mascara_bruta, mascara, linhas, gaps, resumo, imagem_gaps
    (foto com as linhas vermelhas) e imagem_final (imagem_gaps + rodapé).
    """
    img, _ = redimensionar_imagem(img, largura_max)

    # Etapa A: vegetação
    mascara, exg, mascara_bruta = segmentar(img, retornar_etapas=True, **(params_seg or {}))

    # Etapa B: linhas e plantas (coordenadas no espaço alinhado)
    res_linhas = detectar_linhas(mascara)
    linhas = res_linhas["linhas"]

    # Etapa C: gaps = espaço livre entre as bordas das plantas (e até as margens)
    gaps = detectar_gaps_por_vazio(linhas, k_vazio)

    # Etapa D: áreas. A linha inteira (de margem a margem) é a área cultivada.
    centroides_por_linha = [l["centroides"] for l in linhas]
    limites = [((l["pos_perp"], l["limites_y"][0]), (l["pos_perp"], l["limites_y"][1]))
               for l in linhas]
    resumo = calcular_areas(gaps, centroides_por_linha, res_linhas["espacamento_linhas_px"],
                            espacamento_m, limites)
    resumo["n_linhas"] = len(linhas)
    resumo["n_plantas"] = sum(len(c) for c in centroides_por_linha)
    resumo["espacamento_linhas_px"] = res_linhas["espacamento_linhas_px"]
    largura = largura_tipica_planta(linhas)
    resumo["largura_planta_px"] = largura
    resumo["limiar_vazio_px"] = k_vazio * largura if largura else None

    imagem_gaps = desenhar_gaps(img, res_linhas, gaps)
    imagem_final = adicionar_rodape(imagem_gaps, textos_resumo(resumo))
    return {"img": img, "exg": exg, "mascara_bruta": mascara_bruta, "mascara": mascara,
            "linhas": res_linhas, "gaps": gaps, "resumo": resumo,
            "imagem_gaps": imagem_gaps, "imagem_final": imagem_final}


def processar_arquivo(caminho, espacamento_m, k_vazio, mostrar=False, params_seg=None):
    """Lê uma imagem, processa, salva as saídas em resultados/ e devolve o resumo."""
    caminho = Path(caminho)
    img = cv2.imread(str(caminho))
    if img is None:
        raise FileNotFoundError(f"Não foi possível ler a imagem: {caminho}")

    r = processar(img, espacamento_m, k_vazio, params_seg=params_seg)
    nome = nome_saida(caminho)

    salvar_imagem(r["imagem_final"], str(PASTA_RESULTADOS / f"{nome}_gaps.png"))
    plotar_paineis(
        [desenhar_resultado(r["img"], r["linhas"], espaco_original=True, numerar=False),
         r["mascara"], r["imagem_gaps"]],
        ["Linhas detectadas", "Máscara de vegetação", "Gaps (vermelho)"],
        caminho_saida=str(PASTA_RESULTADOS / f"{nome}_painel.png"),
        mostrar=mostrar,
    )
    return r["resumo"]


def caminho_relativo(caminho):
    """Caminho relativo a dados/ (ou só o nome do arquivo, se estiver fora dela)."""
    try:
        return Path(caminho).resolve().relative_to(PASTA_DADOS.resolve())
    except ValueError:
        return Path(Path(caminho).name)


def nome_saida(caminho):
    """Nome-base dos arquivos de saída; inclui as subpastas para não haver colisões."""
    return "__".join(caminho_relativo(caminho).with_suffix("").parts).replace(" ", "_")


def listar_imagens(pasta):
    """Todas as imagens da pasta, inclusive das subpastas."""
    return sorted(p for p in Path(pasta).rglob("*") if p.suffix.lower() in EXTENSOES)


def resolver_caminhos(argumentos):
    """
    Converte os argumentos da linha de comando em uma lista de imagens.

    - Pasta -> todas as imagens dentro dela (recursivo).
    - Nome com espaço sem aspas: o terminal quebra em dois argumentos; aqui eles
      são juntados de volta quando o caminho resultante existe.
    """
    caminhos, i = [], 0
    while i < len(argumentos):
        atual = argumentos[i]
        j = i
        while not Path(atual).exists() and j + 1 < len(argumentos):
            j += 1
            atual = atual + " " + argumentos[j]
        if Path(atual).exists():
            i = j
        else:
            atual = argumentos[i]  # não achou: mantém o original (vai dar erro com aviso)

        p = Path(atual)
        caminhos.extend(listar_imagens(p) if p.is_dir() else [p])
        i += 1
    return caminhos


def main():
    ap = argparse.ArgumentParser(description="AgroGap: detecção de falhas de plantio e área perdida")
    ap.add_argument("imagens", nargs="*", help="imagens ou pastas (padrão: todas de dados/)")
    ap.add_argument("--espacamento", type=float, default=0.5,
                    help="espaçamento real entre linhas em metros (padrão: 0.5)")
    ap.add_argument("--k-vazio", type=float, default=2.0,
                    help="é gap se o espaço livre >= K x largura da planta (padrão: 2.0; "
                         "menor = mais sensível)")
    ap.add_argument("--mostrar", action="store_true", help="abre uma janela com o painel de cada imagem")
    ap.add_argument("--abertura", type=int, default=None,
                    help="kernel (ímpar) da abertura morfológica; maior = limpeza mais forte (padrão: 5)")
    ap.add_argument("--area-min", type=int, default=None,
                    help="área mínima, em pixels, de um componente para ser planta (padrão: 60)")
    ap.add_argument("--fracao-min", type=float, default=None,
                    help="descarta componentes menores que essa fração da mediana (padrão: 0.3)")
    args = ap.parse_args()

    params_seg = {}
    if args.abertura is not None:
        params_seg["kernel_abertura"] = args.abertura
    if args.area_min is not None:
        params_seg["area_min"] = args.area_min
    if args.fracao_min is not None:
        params_seg["fracao_mediana"] = args.fracao_min

    caminhos = resolver_caminhos(args.imagens) if args.imagens else listar_imagens(PASTA_DADOS)
    if not caminhos:
        raise SystemExit(f"Nenhuma imagem encontrada em {PASTA_DADOS}")

    campos = ["arquivo", "n_linhas", "n_plantas", "espacamento_linhas_px", "n_gaps",
              "area_gaps_m2", "area_cultivada_m2", "percentual_perdido"]
    linhas_csv = []

    for caminho in caminhos:
        try:
            resumo = processar_arquivo(caminho, args.espacamento, args.k_vazio,
                                       args.mostrar, params_seg)
        except Exception as erro:  # uma imagem com problema não derruba o lote
            dica = ""
            if not Path(caminho).exists():
                dica = " (arquivo não encontrado: confira o caminho; nomes com espaço precisam de aspas)"
            print(f"[FALHOU] {caminho.name}: {erro}{dica}")
            continue

        print(f"\n[OK] {caminho.name}")
        for t in textos_resumo(resumo):
            print("     " + t)
        linhas_csv.append({"arquivo": caminho_relativo(caminho).as_posix(),
                           **{c: round(resumo[c], 2) for c in campos[1:]}})

    if linhas_csv:
        PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
        with open(PASTA_RESULTADOS / "resumo.csv", "w", newline="", encoding="utf-8-sig") as f:
            escritor = csv.DictWriter(f, fieldnames=campos)
            escritor.writeheader()
            escritor.writerows(linhas_csv)
        print(f"\nResumo salvo em {PASTA_RESULTADOS / 'resumo.csv'}")


if __name__ == "__main__":
    main()