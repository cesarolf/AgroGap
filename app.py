import sys
from pathlib import Path
 
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st
 
st.set_page_config(page_title="AgroGap · Análise do plantio", page_icon="🌱")
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
try:
    import cv2
    from src.linhas import desenhar_resultado
    from src.main import processar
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
    "Falhas": "Os traços vermelhos indicam os trechos de linha classificados como falhas de plantio.",
}
 
# Um trecho livre é falha quando mede pelo menos K_VAZIO larguras de planta
# (mesmo valor padrão da linha de comando: python src/main.py --k-vazio).
K_VAZIO = 2.0
 
 
def registrar(etapas, nome, imagem):
    formato = ".png" if imagem.ndim == 2 else ".jpg"
    ok, dados = cv2.imencode(formato, imagem)
    if not ok:
        raise ValueError(f"Falha ao preparar a visualização: {nome}")
    etapas[nome] = dados.tobytes()
 
 
def analisar_foto(arquivo, distancia_cm, etapas):
    """
    Roda o mesmo pipeline da linha de comando (src/main.py: processar) e guarda
    as imagens de cada etapa para a seção "Como foi calculado".
    """
    arquivo.seek(0)
    with Image.open(arquivo) as foto:
        rgb = np.asarray(ImageOps.exif_transpose(foto).convert("RGB"))
 
    # Sem a cultura, a escala em metros é desconhecida; o percentual não depende dela.
    espacamento_m = distancia_cm / 100 if distancia_cm is not None else 1.0
    r = processar(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), espacamento_m, K_VAZIO)
    resumo = r["resumo"]
    if resumo["n_plantas"] < 2:
        raise ValueError("Há poucas plantas para comparar o espaçamento.")
 
    registrar(etapas, "Original", r["img"])
    registrar(etapas, "Índice ExG", r["exg"])
    registrar(etapas, "Máscara de Otsu", r["mascara_bruta"])
    registrar(etapas, "Máscara limpa", r["mascara"])
    registrar(etapas, "Máscara alinhada", r["linhas"]["mascara_alinhada"])
    registrar(etapas, "Linhas e centroides", desenhar_resultado(r["img"], r["linhas"], numerar=False))
    registrar(etapas, "Falhas", r["imagem_gaps"])
 
    return dict(etapas=etapas, quantidade=resumo["n_gaps"], percentual=resumo["percentual_perdido"],
                area=resumo["area_gaps_m2"] if distancia_cm is not None else None,
                linhas=resumo["n_linhas"], centroides=resumo["n_plantas"],
                espacamento_px=resumo["espacamento_linhas_px"], angulo=r["linhas"]["angulo"],
                largura_planta_px=resumo["largura_planta_px"], limiar_px=resumo["limiar_vazio_px"])
 
 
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
    st.caption("Sem uma referência de escala, serão exibidas as falhas e o percentual da área cultivada.")
 
chave_lote = ("cultura-v2", tuple(f.file_id for f in fotos), cultura)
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
        st.write(f"{situacao(indice)} · {item['percentual']:.1f}% da área cultivada")
        if item["area"] is not None:
            st.write(f"Área de plantio associada às possíveis falhas (estimativa): {item['area']:.3f} m²")
 
    etapas = item["etapas"]
    if "Falhas" in etapas:
        st.image(etapas["Falhas"], caption=LEGENDAS["Falhas"])
 
    if etapas:  # em caso de erro não há etapas para mostrar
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
                    st.write(f"{item['quantidade']} trechos classificados como falha.")
                    st.write("Medimos o espaço livre entre as bordas de plantas vizinhas da mesma linha e "
                             "também entre a margem da foto e a primeira e a última planta de cada linha.")
                    st.write(f"A largura típica de uma planta (mediana) é de {item['largura_planta_px']:.1f} px. "
                             f"Um trecho é falha quando o espaço livre mede pelo menos {K_VAZIO:g} vezes essa "
                             f"largura, ou seja, {item['limiar_px']:.1f} px ou mais. Esse critério não depende "
                             "da distância entre os centros das plantas, que fica menor quando elas nascem "
                             "em pares ou grupos e esconderia falhas reais.")
                    st.write("O percentual divide a área das falhas pela área cultivada, que é o comprimento "
                             "de cada linha, de margem a margem da foto, vezes o espaçamento entre linhas. "
                             "Do comprimento de cada falha descontamos o vazio normal entre plantas vizinhas.")
                    if distancia is not None:
                        st.write(f"Para {cultura.lower()}, assumimos que {item['espacamento_px']:.1f} px entre linhas representam {distancia:g} cm. "
                                 "A área é o comprimento marcado convertido em metros vezes a distância entre linhas.")
 