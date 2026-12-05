"""
main.py - Integração do AgroGap: segmentação -> linhas -> gaps -> áreas.
 
Uso (de qualquer pasta):
    python src/main.py                         # processa todas as imagens de dados/
    python src/main.py dados/foto.jpeg         # processa só uma imagem
    python src/main.py dados/gaps_originais    # processa uma pasta (inclusive subpastas)
    python src/main.py "dados/pasta/foto 1.png"  # nomes com espaço: use aspas
    python src/main.py --espacamento 0.45      # espaçamento REAL entre linhas (m)
    python src/main.py --mostrar               # abre uma janela com o painel de cada imagem
    python src/main.py --abertura 7            # limpeza mais forte (kernel da abertura, ímpar)
 
Saídas em resultados/:
    <nome>_gaps.png    foto original com os gaps em vermelho e o resumo
    <nome>_painel.png  painel com as etapas (linhas, máscara, resultado)
    resumo.csv         uma linha por imagem, com as métricas (tabela do vídeo/README)
 
A função processar(img, ...) pode ser reutilizada pela interface (Streamlit etc.).
"""
 
import argparse
import csv
from pathlib import Path
 
import cv2
import numpy as np
 
from area import analisar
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
def desenhar_gaps(img, res_linhas, gaps, espacamento_px, resumo, alpha=0.45):
    """
    Pinta cada gap de vermelho sobre a foto ORIGINAL.
 
    O retângulo de cada gap tem comprimento = comprimento do gap e largura =
    espaçamento entre linhas: é exatamente a área que o area.py contabiliza.
    As coordenadas dos gaps estão no espaço alinhado, então voltam para a foto
    original pela matriz inversa da rotação.
    """
    Minv = cv2.invertAffineTransform(res_linhas["matriz_rotacao"])
 
    def para_original(p):
        return Minv @ np.array([p[0], p[1], 1.0])
 
    sobreposicao = img.copy()
    meia_largura = espacamento_px / 2
    for g in gaps:
        p0, p1 = np.array(g["p_ini"]), np.array(g["p_fim"])
        d = p1 - p0
        comp = np.linalg.norm(d)
        if comp == 0:
            continue
        u = d / comp
        normal = np.array([-u[1], u[0]])
        cantos = [p0 + normal * meia_largura, p1 + normal * meia_largura,
                  p1 - normal * meia_largura, p0 - normal * meia_largura]
        poligono = np.array([para_original(c) for c in cantos]).round().astype(np.int32)
        cv2.fillPoly(sobreposicao, [poligono], (0, 0, 255))
 
    saida = cv2.addWeighted(sobreposicao, alpha, img, 1 - alpha, 0)
 
    # Plantas detectadas (pontos verdes)
    for linha in res_linhas["linhas"]:
        for cx, cy in linha["centroides"]:
            x, y = para_original((cx, cy))
            cv2.circle(saida, (int(round(x)), int(round(y))), 3, (0, 255, 0), -1)
 
    # Caixa de texto com o resumo (sem acentos: o OpenCV não desenha acentos)
    escala = max(0.5, img.shape[1] / 1600)
    textos = [
        f"Gaps: {resumo['n_gaps']}",
        f"Area perdida: {resumo['area_gaps_m2']:.1f} m2 ({resumo['percentual_perdido']:.1f}%)",
        f"Area cultivada: {resumo['area_cultivada_m2']:.1f} m2",
    ]
    fonte, esp = cv2.FONT_HERSHEY_SIMPLEX, max(1, int(round(2 * escala)))
    altura_linha = int(34 * escala)
    largura_caixa = max(cv2.getTextSize(t, fonte, 0.8 * escala, esp)[0][0] for t in textos) + 20
    cv2.rectangle(saida, (10, 10), (10 + largura_caixa, 20 + altura_linha * len(textos)),
                  (0, 0, 0), -1)
    for i, t in enumerate(textos):
        cv2.putText(saida, t, (20, 10 + altura_linha * (i + 1)), fonte, 0.8 * escala,
                    (255, 255, 255), esp, cv2.LINE_AA)
    return saida
 
 
# --------------------------------------------------------------------------- #
# Pipeline completo
# --------------------------------------------------------------------------- #
def processar(img, espacamento_m=0.5, fator=1.5, largura_max=1600, params_seg=None):
    """
    Executa todo o pipeline numa imagem BGR (já lida com cv2.imread).
 
    espacamento_m: espaçamento real entre linhas da cultura, em metros
                   (soja ~0,45-0,50; milho ~0,45-0,90). Define a escala px -> m.
    fator:         é gap se a distância entre plantas > fator * espaçamento mediano.
    params_seg:    dict opcional com parâmetros de segmentar() (kernel_abertura,
                   area_min, fracao_mediana...).
 
    Retorna um dict com: img, mascara, linhas, gaps, resumo, imagem_final.
    """
    img, _ = redimensionar_imagem(img, largura_max)
 
    # Etapa A: vegetação
    mascara = segmentar(img, **(params_seg or {}))
 
    # Etapa B: linhas e plantas (coordenadas no espaço alinhado)
    res_linhas = detectar_linhas(mascara)
 
    # Etapas C e D: gaps e áreas (gaps.py e area.py esperam só os centroides de cada linha)
    centroides_por_linha = [l["centroides"] for l in res_linhas["linhas"]]
    # Início e fim de cada linha dentro da foto: permite detectar falhas até as margens
    limites = [((l["pos_perp"], l["limites_y"][0]), (l["pos_perp"], l["limites_y"][1]))
               for l in res_linhas["linhas"]]
    gaps, resumo = analisar(centroides_por_linha, res_linhas["espacamento_linhas_px"],
                            espacamento_m, fator, limites)
    resumo["n_linhas"] = len(centroides_por_linha)
    resumo["n_plantas"] = sum(len(c) for c in centroides_por_linha)
    resumo["espacamento_linhas_px"] = res_linhas["espacamento_linhas_px"]
 
    imagem_final = desenhar_gaps(img, res_linhas, gaps, res_linhas["espacamento_linhas_px"], resumo)
    return {"img": img, "mascara": mascara, "linhas": res_linhas, "gaps": gaps,
            "resumo": resumo, "imagem_final": imagem_final}
 
 
def processar_arquivo(caminho, espacamento_m, fator, mostrar=False, params_seg=None):
    """Lê uma imagem, processa, salva as saídas em resultados/ e devolve o resumo."""
    caminho = Path(caminho)
    img = cv2.imread(str(caminho))
    if img is None:
        raise FileNotFoundError(f"Não foi possível ler a imagem: {caminho}")
 
    r = processar(img, espacamento_m, fator, params_seg=params_seg)
    nome = nome_saida(caminho)
 
    salvar_imagem(r["imagem_final"], str(PASTA_RESULTADOS / f"{nome}_gaps.png"))
    plotar_paineis(
        [desenhar_resultado(r["img"], r["linhas"], espaco_original=True, numerar=False),
         r["mascara"], r["imagem_final"]],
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
    ap.add_argument("imagens", nargs="*", help="caminhos das imagens (padrão: todas de dados/)")
    ap.add_argument("--espacamento", type=float, default=0.5,
                    help="espaçamento real entre linhas em metros (padrão: 0.5)")
    ap.add_argument("--fator", type=float, default=1.5,
                    help="fator do espaçamento mediano a partir do qual há gap (padrão: 1.5)")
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
            resumo = processar_arquivo(caminho, args.espacamento, args.fator, args.mostrar, params_seg)
        except Exception as erro:  # uma imagem com problema não derruba o lote
            dica = ""
            if not Path(caminho).exists():
                dica = " (arquivo não encontrado: confira o caminho; nomes com espaço precisam de aspas)"
            print(f"[FALHOU] {caminho.name}: {erro}{dica}")
            continue
 
        print(f"[OK] {caminho.name}: {resumo['n_linhas']} linhas, {resumo['n_plantas']} plantas, "
              f"{resumo['n_gaps']} gaps, {resumo['area_gaps_m2']:.1f} m2 perdidos "
              f"({resumo['percentual_perdido']:.1f}% de {resumo['area_cultivada_m2']:.1f} m2)")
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