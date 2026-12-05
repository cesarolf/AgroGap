import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st

st.set_page_config(page_title="AgroGap · Análise do plantio", page_icon="🌱")
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
try:
    import cv2
    from src.area import calcular_areas, comprimento_linha_px
    from src.gaps import detectar_gaps, ordenar_plantas
    from src.linhas import detectar_linhas, desenhar_resultado
    from src.segmentacao import segmentar
    from src.utils import redimensionar_imagem
except ImportError as erro:
    st.error(f"Não foi possível carregar o programa de análise: {erro}. Confira a pasta src e as dependências.")
    st.stop()


LEGENDAS = {
    "Original": "Foto na resolução usada na análise.",
    "Índice ExG": "Calculamos 2g − r − b com os canais normalizados. Tons claros indicam maior excesso de verde.",
    "Máscara de Otsu": "Suavizamos o ExG com um filtro gaussiano. Otsu escolhe o limiar que separa vegetação (branco) e fundo (preto).",
    "Máscara limpa": "Vegetação após abertura, fechamento e remoção de componentes pequenos.",
    "Máscara alinhada": "Máscara rotacionada para deixar as linhas de plantio verticais.",
    "Linhas e centroides": "Cada cor identifica uma linha. Os pontos representam componentes associados a ela.",
    "Intervalos candidatos": "Os traços amarelos mostram intervalos anormalmente longos antes da conferência da vegetação.",
    "Falhas": "Os traços vermelhos indicam os trechos classificados como possíveis falhas.",
}


def registrar(etapas, nome, imagem):
    formato = ".png" if imagem.ndim == 2 else ".jpg"
    ok, dados = cv2.imencode(formato, imagem)
    if not ok:
        raise ValueError(f"Falha ao preparar a visualização: {nome}")
    etapas[nome] = dados.tobytes()


FATOR_CANDIDATO = 1.8
MIN_SOLO_RELATIVO = 0.65


def confirmar_solo(candidatos, resultado, linhas, ocupada):
    """Confere uma faixa ao redor de cada candidato na máscara alinhada."""
    distancias = [np.linalg.norm(np.diff(ordenar_plantas(l), axis=0), axis=1) for l in linhas]
    global_px = np.median(np.concatenate(distancias))
    validos = []
    for gap in candidatos:
        k = gap["linha"]
        ref = np.median(distancias[k]) if len(linhas[k]) >= 4 else global_px
        inicio, fim = sorted((gap["p_ini"], gap["p_fim"]), key=lambda p: p[1])
        y = np.arange(int(np.ceil(inicio[1])), int(np.floor(fim[1])) + 1)
        if len(y) < 2:
            continue
        x = np.interp(y, [inicio[1], fim[1]], [inicio[0], fim[0]])
        # A faixa inclui a espessura do traço e uma margem proporcional à entrelinha.
        raio = max(5, int(round(0.08 * resultado["espacamento_linhas_px"])))
        xx = np.rint(x).astype(int)[:, None] + np.arange(-raio, raio + 1)
        dentro = (xx >= 0) & (xx < ocupada.shape[1])
        xx = np.clip(xx, 0, ocupada.shape[1] - 1)
        livre = np.all(dentro & (ocupada[y[:, None], xx] == 0)
                       & (resultado["mascara_valida"][y[:, None], xx] > 0), axis=1)
        bordas = np.flatnonzero(np.diff(np.r_[False, livre, False])).reshape(-1, 2)
        if not len(bordas):
            continue
        a, b = max(bordas, key=lambda par: par[1] - par[0])
        # Recua das bordas para não desenhar a ponta arredondada sobre uma folha.
        a, b = a + 3, b - 4
        if b <= a or y[b] - y[a] < MIN_SOLO_RELATIVO * ref:
            continue
        validos.append(dict(linha=k, p_ini=(x[a], y[a]), p_fim=(x[b], y[b]),
                            comprimento_px=float(np.hypot(x[b]-x[a], y[b]-y[a]))))
    return validos


def analisar_foto(arquivo, distancia_cm, etapas):
    arquivo.seek(0)
    with Image.open(arquivo) as foto:
        rgb = np.asarray(ImageOps.exif_transpose(foto).convert("RGB"))
    img, _ = redimensionar_imagem(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), largura_max=1600)
    registrar(etapas, "Original", img)
    limpa, exg, bruta = segmentar(img, retornar_etapas=True)
    registrar(etapas, "Índice ExG", exg)
    registrar(etapas, "Máscara de Otsu", bruta)
    registrar(etapas, "Máscara limpa", limpa)
    resultado = detectar_linhas(limpa)
    registrar(etapas, "Máscara alinhada", resultado["mascara_alinhada"])
    registrar(etapas, "Linhas e centroides", desenhar_resultado(img, resultado, numerar=False))
    linhas = [linha["centroides"] for linha in resultado["linhas"]]
    comprimento = sum(comprimento_linha_px(linha) for linha in linhas)
    if comprimento <= 0 or sum(max(0, len(linha) - 1) for linha in linhas) < 2:
        raise ValueError("Há poucas plantas para comparar o espaçamento.")
    candidatos = detectar_gaps(linhas, fator=FATOR_CANDIDATO)
    h, w = resultado["mascara_alinhada"].shape
    ocupada = cv2.warpAffine(cv2.bitwise_or(bruta, limpa), resultado["matriz_rotacao"],
                             (w, h), flags=cv2.INTER_NEAREST)
    gaps = confirmar_solo(candidatos, resultado, linhas, ocupada)
    percentual = 100 * sum(g["comprimento_px"] for g in gaps) / comprimento
    area = None
    if distancia_cm is not None:
        resumo = calcular_areas(gaps, linhas, resultado["espacamento_linhas_px"], distancia_cm / 100)
        area = resumo["area_gaps_m2"]
        percentual = resumo["percentual_perdido"]

    inversa = cv2.invertAffineTransform(resultado["matriz_rotacao"])
    for nome, trechos, cor in [("Intervalos candidatos", candidatos, (0, 210, 255)),
                               ("Falhas", gaps, (0, 0, 215))]:
        painel = img.copy()
        for gap in trechos:
            pontos = []
            for chave in ("p_ini", "p_fim"):
                x, y = gap[chave]
                pontos.append(tuple(int(round(v)) for v in inversa @ [x, y, 1]))
            cv2.line(painel, *pontos, cor, 3, cv2.LINE_AA)
        registrar(etapas, nome, painel)
    return dict(etapas=etapas, candidatos=len(candidatos), quantidade=len(gaps), percentual=percentual, area=area,
                linhas=len(linhas), centroides=sum(map(len, linhas)),
                espacamento_px=resultado["espacamento_linhas_px"], angulo=resultado["angulo"])


st.title("AgroGap")
st.header("Análise do plantio")
fotos = st.file_uploader(
    "Selecione as fotos da lavoura",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
    help="Escolha fotos tiradas de cima, com as linhas de plantio visíveis.",
)

validas = 0
if fotos:
    st.subheader("Conferir fotos")
    for indice, arquivo in enumerate(fotos):
        if indice % 3 == 0:
            colunas = st.columns(3)
        with colunas[indice % 3]:
            try:
                arquivo.seek(0)
                with Image.open(arquivo) as foto:
                    foto.thumbnail((360, 240))
                    miniatura = ImageOps.exif_transpose(foto).convert("RGB")
                st.image(miniatura, caption=arquivo.name)
                validas += 1
            except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
                st.warning(f"Não foi possível ler {arquivo.name}.")

ESPACAMENTO_REFERENCIA_CM = {
    "Soja": 45,
    "Milho": 50,
    "Feijão-comum": 50,
    "Girassol": 70,
    "Sorgo granífero": 50,
    "Outra / não sei": None,
}
cultura = st.selectbox("Qual é a cultura destas fotos?", list(ESPACAMENTO_REFERENCIA_CM),
                       index=None, placeholder="Selecione a cultura do lote")
distancia = ESPACAMENTO_REFERENCIA_CM.get(cultura)
if distancia is not None:
    st.caption(f"Para {cultura.lower()}, a estimativa usa {distancia} cm entre linhas. "
               "O espaçamento real pode variar de um plantio para outro.")
elif cultura is not None:
    st.caption("Sem uma referência de escala, serão exibidas as falhas e o percentual do trecho analisado.")

chave_lote = ("cultura-v1", tuple(f.file_id for f in fotos), cultura)
if st.session_state.get("chave_lote") != chave_lote:
    st.session_state.pop("resultados", None)
    st.session_state.chave_lote = chave_lote

rotulo = f"Analisar {len(fotos)} fotos" if len(fotos) > 1 else "Analisar foto"
if st.button(rotulo, type="primary", disabled=not validas or cultura is None):
    resultados = []
    progresso = st.progress(0)
    for indice, arquivo in enumerate(fotos, 1):
        progresso.progress((indice - 1) / len(fotos), text=f"Foto {indice} de {len(fotos)} · {arquivo.name}")
        etapas = {}
        try:
            resultados.append(analisar_foto(arquivo, distancia, etapas))
        except (ValueError, IndexError, OSError, ArithmeticError, cv2.error, Image.DecompressionBombError) as erro:
            resultados.append({"erro": str(erro), "etapas": etapas})
    progresso.empty()
    st.session_state.resultados = resultados

if "resultados" in st.session_state:
    resultados = st.session_state.resultados
    avaliadas = sum("erro" not in item for item in resultados)
    st.header("Resultado do lote")
    st.write(f"{len(fotos)} no lote · {avaliadas} avaliadas · {len(fotos) - avaliadas} inconclusivas")
    def situacao(indice):
        item = resultados[indice]
        if "erro" in item:
            return "Inconclusiva"
        n = item["quantidade"]
        if n == 0:
            return "Nenhuma falha detectada"
        return "1 possível falha" if n == 1 else f"{n} possíveis falhas"

    indice = st.selectbox("Foto para inspecionar", range(len(fotos)),
                          format_func=lambda i: f"{i + 1}. {fotos[i].name} · {situacao(i)}")
    item = resultados[indice]
    if "erro" in item:
        st.warning(f"Análise inconclusiva. {item['erro']}")
    else:
        st.write(f"{situacao(indice)} · {item['percentual']:.1f}% do trecho analisado")
        if item["area"] is not None:
            st.write(f"Área de plantio associada às possíveis falhas (estimativa): {item['area']:.3f} m²")

    etapas = item["etapas"]
    if "Falhas" in etapas:
        st.image(etapas["Falhas"], caption=LEGENDAS["Falhas"])

    with st.expander("Como foi calculado"):
        for numero, (nome, imagem) in enumerate(etapas.items(), 1):
            st.subheader(f"{numero}. {nome}")
            st.image(imagem, caption=LEGENDAS[nome])
            if nome == "Máscara alinhada" and "angulo" in item:
                st.write(f"Rotação aplicada: {item['angulo']:.2f}°.")
            if nome == "Linhas e centroides" and "linhas" in item:
                st.write(f"{item['linhas']} linhas, {item['centroides']} centroides. "
                         f"Espaçamento mediano entre linhas: {item['espacamento_px']:.1f} px.")
            if nome == "Falhas":
                st.write(f"{item['candidatos']} intervalos candidatos → {item['quantidade']} trechos aceitos.")
                st.write("Comparamos plantas consecutivas da mesma linha. O intervalo precisa superar "
                         "1,8 vez a distância mediana entre plantas. Em linhas com menos de quatro plantas, "
                         "usamos a mediana dos intervalos de todas as linhas da foto. Descontamos um "
                         "espaçamento normal e verificamos o solo no trecho restante.")
                st.write("Em uma faixa ao redor do traço, procuramos solo contínuo tanto na máscara de Otsu "
                         "quanto na limpa. Após recuar das bordas, o trecho livre precisa medir pelo menos "
                         "65% do espaçamento de referência. Marcamos somente o maior trecho que passou.")
                st.write("O percentual divide a soma dos comprimentos marcados pela soma dos comprimentos "
                         "das linhas, da primeira à última planta detectada de cada linha.")
                if distancia is not None:
                    st.write(f"Para {cultura.lower()}, assumimos que {item['espacamento_px']:.1f} px entre linhas representam {distancia:g} cm. "
                             "A área é o comprimento marcado convertido em metros vezes a distância entre linhas.")
        if "erro" in item:
            st.caption("A sequência termina na última etapa concluída.")
