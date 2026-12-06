# AgroGap

Detecção de falhas de plantio em fotos aéreas de lavouras, com Visão Computacional clássica.

Trabalho final da disciplina de Visão Computacional. O sistema recebe uma foto de uma lavoura vista de cima, identifica as plantas e as linhas de plantio, localiza os **gaps** (trechos de linha onde deveria haver plantas e não há) e calcula a **área perdida** por essas falhas.

> O AgroGap **não** identifica a causa das falhas (compactação do solo, doenças, falha na semente, profundidade da semeadora etc.). O objetivo é apenas localizar onde o plantio falhou e quantificar a área afetada.

---

## Sumário

1. [Como funciona](#como-funciona)
2. [Estrutura do projeto](#estrutura-do-projeto)
3. [Instalação](#instalação)
4. [Como executar](#como-executar)
5. [Saídas](#saídas)
6. [Resultados](#resultados)
7. [Limitações](#limitações)
8. [Melhorias futuras](#melhorias-futuras)
9. [Dados e referências](#dados-e-referências)
10. [Autoras](#autoras)

---

## Como funciona

Todo o processamento usa técnicas clássicas (sem redes neurais), com OpenCV, NumPy e SciPy.

```
foto  ->  segmentação  ->  linhas de plantio  ->  gaps  ->  áreas
          (src/segmentacao.py)  (src/linhas.py)  (src/gaps.py)  (src/area.py)
```

### 1. Segmentação da vegetação (`src/segmentacao.py`)

- **Índice ExG (Excess Green):** `ExG = 2g − r − b`, calculado sobre os canais normalizados (cada canal dividido pela soma R+G+B). A normalização reduz a influência da iluminação. Plantas têm ExG alto; solo, baixo.
- **Limiarização de Otsu:** depois de um blur gaussiano 5×5, o método de Otsu escolhe sozinho o limiar que separa vegetação e solo pelo histograma.
- **Limpeza morfológica:** abertura (remove ruído), fechamento (preenche buracos nas plantas) e remoção de componentes pequenos, tanto por área mínima absoluta quanto por fração da mediana das áreas.

Resultado: uma máscara binária (255 = vegetação).

### 2. Linhas de plantio e plantas (`src/linhas.py`)

- **Inclinação das linhas:** a máscara é rotacionada em vários ângulos (busca grossa e depois fina); o ângulo escolhido é o de maior variância da soma de pixels por coluna, que é quando as linhas ficam alinhadas na vertical.
- **Alinhamento:** a imagem é rotacionada com o canvas ampliado, para não cortar plantas nas bordas.
- **Posição das linhas:** o espaçamento aproximado é estimado pela autocorrelação do perfil de projeção; os picos do perfil suavizado (`scipy.signal.find_peaks`) dão a posição de cada linha.
- **Plantas por linha:** componentes conectados (`cv2.connectedComponentsWithStats`) são associados à linha mais próxima. Componentes longe de qualquer linha (provável mato) são descartados, e componentes muito grandes são marcados como possível fusão de plantas.

### 3. Detecção de gaps (`src/gaps.py`)

Mede-se o **espaço livre entre as bordas** de plantas vizinhas na mesma linha, e entre a margem da foto e a primeira/última planta. Há gap quando esse espaço é maior ou igual a `k` vezes a largura típica de uma planta (padrão `k = 2,0`, ou seja, cabem pelo menos duas plantas).

Esse critério foi preferido ao da distância entre centroides porque plantas que nascem em pares ou grupos reduzem a mediana das distâncias e escondem falhas reais. A função `detectar_gaps()` (critério antigo, por centroides) continua no arquivo para comparação.

### 4. Área perdida (`src/area.py`)

- **Escala pixel → metro:** o espaçamento entre linhas detectado (em pixels) é comparado ao espaçamento real da cultura (soja ≈ 0,45–0,50 m, milho ≈ 0,45–0,90 m): `px_por_m = espaçamento_px / espaçamento_m`. Assume foto vista de cima.
- **Área de um gap** = comprimento do gap × espaçamento entre linhas. Do comprimento é descontado o vazio "normal" entre plantas vizinhas, para não contar o espaço natural ao lado de uma planta faltando.
- **Área cultivada** = soma dos comprimentos das linhas (de margem a margem da foto) × espaçamento entre linhas.
- **% perdido** = área dos gaps ÷ área cultivada.

### Interface (`app.py`)

A interface em Streamlit chama o **mesmo pipeline** da linha de comando (`processar()` em `src/main.py`, com `k = 2,0`), então os dois modos dão o mesmo resultado para a mesma foto. Além do resultado, ela mostra cada etapa do processamento na seção "Como foi calculado": ExG, máscara de Otsu, máscara limpa, máscara alinhada, linhas e plantas, e falhas. Sem a cultura (escala desconhecida), exibe apenas a porcentagem de área cultivada, que não depende da escala.

---

## Estrutura do projeto

```text
AgroGap/
├── README.md
├── requirements.txt
├── app.py                  # interface web (Streamlit), usa o pipeline de src/main.py
├── src/
│   ├── main.py             # pipeline completo (linha de comando e função processar())
│   ├── segmentacao.py      # ExG + Otsu + morfologia
│   ├── linhas.py           # inclinação, linhas de plantio e plantas
│   ├── gaps.py             # detecção de gaps
│   ├── area.py             # conversão para metros e área perdida
│   └── utils.py            # funções auxiliares (redimensionar, salvar, plotar)
├── dados/                  # imagens de entrada (originais e com gaps artificiais)
├── resultados/             # saídas geradas pela aplicação
└── apresentacao/
    └── link_ou_arquivo_do_video
```

---

## Instalação

Requer Python 3.10 ou superior.

```bash
# 1. Clonar o repositório
git clone <https://github.com/cesarolf/AgroGap>
cd AgroGap

# 2. Criar e ativar um ambiente virtual
python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Linux / macOS:
source venv/bin/activate

# 3. Instalar as dependências
pip install -r requirements.txt
```

Bibliotecas usadas: `opencv-python`, `numpy`, `scipy`, `matplotlib`, `pillow` e `streamlit` (interface).

> No PowerShell, se a ativação do ambiente for bloqueada, rode uma vez `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

---

## Como executar

### Interface web

```bash
streamlit run app.py
```

Selecione as fotos, escolha a cultura (define o espaçamento entre linhas de referência) e clique em **Analisar**. A interface mostra as falhas encontradas, a porcentagem da área cultivada, a área estimada e, em "Como foi calculado", cada etapa do processamento.

### Linha de comando

```bash
python src/main.py                              # todas as imagens de dados/ (inclusive subpastas)
python src/main.py dados/foto.jpeg              # uma imagem
python src/main.py dados/gaps_originais         # uma pasta
python src/main.py "dados/pasta/foto 1.png"     # nomes com espaço: use aspas
python src/main.py --espacamento 0.45           # espaçamento real entre linhas, em metros
```

| Opção | Padrão | O que faz |
|---|---|---|
| `--espacamento` | `0.5` | Espaçamento real entre linhas (m). Define a escala pixel → metro. |
| `--k-vazio` | `2.0` | É gap se o espaço livre ≥ K × largura da planta. Menor = mais sensível. |
| `--abertura` | `5` | Kernel (ímpar) da abertura morfológica. Maior = limpeza mais forte. |
| `--area-min` | `60` | Área mínima (px) de um componente para ser considerado planta. |
| `--fracao-min` | `0.3` | Descarta componentes menores que essa fração da mediana das áreas. |
| `--mostrar` | desligado | Abre uma janela com o painel de cada imagem. |

Se a estimativa de `--espacamento` estiver errada, a porcentagem perdida continua correta, mas os valores em m² mudam.

---

## Saídas

Em `resultados/`:

- `<nome>_gaps.png`: foto original com os gaps desenhados como **linhas vermelhas** sobre a linha de plantio, e uma faixa abaixo com o resumo.
- `<nome>_painel.png`: painel com as etapas (linhas detectadas, máscara de vegetação e resultado final).
- `resumo.csv`: uma linha por imagem, com número de linhas, plantas, gaps, área perdida, área cultivada e porcentagem perdida.

O resumo também é impresso no terminal. Exemplo (espaçamento de 0,5 m):

```text
[OK] foto.png
     Gaps: 22   |   Linhas: 3   |   Plantas: 34
     Área perdida: 4.72 m²  (67.2% da área cultivada de 7.03 m²)
```

![Exemplo de resultado](resultados/exemplo_gaps.png)

---

## Resultados

### Validação em imagem real anotada

Em uma foto real de lavoura em estágio inicial, com 3 linhas e plantas esparsas, os gaps foram marcados manualmente (gabarito) e comparados ao resultado do sistema:

| Métrica | Valor |
|---|---|
| Gaps do gabarito encontrados | **19 de 19** (cobertura ≥ 50% do trecho marcado) |
| Gaps detectados além do gabarito | 3 (dois em pontas de linha e um quase no limite do critério) |

O critério de gap foi definido a partir dessa análise: todos os vazios marcados no gabarito tinham espaço livre ≥ ~2 larguras de planta, e todos os não marcados tinham menos que isso.

---

## Limitações

- **Plantas que se tocam** viram um único componente. O sistema as marca como possível fusão, mas não as separa.
- **Linhas retas e paralelas:** a estimativa de inclinação assume esse formato. Plantio em curvas de nível ou em arco não é tratado.
- **Linha inteira sem plantas:** como as linhas são encontradas a partir das plantas, uma linha totalmente falha não é detectada.
- **Mato e ervas daninhas verdes** têm a mesma assinatura de cor das plantas. Parte é descartada por estar longe das linhas, mas mato sobre a linha de plantio pode esconder uma falha.
- **Estágio da cultura:** em plantas já grandes, com a copa fechada, as linhas e as plantas deixam de ser distinguíveis.
- **Iluminação e sombras:** sombras intensas e solo esverdeado podem afetar o índice ExG e o limiar de Otsu. O Otsu também assume que a foto contém solo e vegetação.
- **Escala aproximada:** a conversão para metros assume foto ortogonal (vista de cima) e depende do espaçamento real informado, que pode variar de um plantio para outro.
- **Margens da foto:** o sistema supõe que a linha continua até a borda da imagem. Se a linha realmente termina no meio da foto (fim do talhão), o trecho final será contado como falha.
- **Critério de gap baseado na largura da planta:** pressupõe que o espaço normal entre plantas boas é menor que 2 larguras de planta. Em culturas plantadas com grande espaçamento, é preciso aumentar `--k-vazio`.

---

## Melhorias futuras

- Separar plantas fundidas (transformada de distância, divisão pela área típica).
- Linhas curvas, com ajuste por segmentos ou por curvas.
- Detectar linhas inteiras ausentes usando o espaçamento regular entre linhas vizinhas.
- Detecção de plantas com aprendizado profundo (por exemplo, YOLO), mantendo a lógica de linhas e gaps.
- Trabalhar com ortomosaicos georreferenciados, para obter a área em hectares sem depender do espaçamento informado.
- Estimar automaticamente o estágio da cultura e a densidade esperada de plantas.

---

## Dados e referências

- **Imagens:** [PREENCHER: origem das fotos originais (fonte, autor, licença) e como foram gerados os gaps artificiais].
- Referências usadas: documentação do [OpenCV](https://docs.opencv.org/) e do [SciPy](https://docs.scipy.org/); índice Excess Green (ExG) para segmentação de vegetação em imagens RGB; método de Otsu para limiarização.

---

## Autores

- César Oliveira
- Eduarda Campos

Vídeo de apresentação: [PREENCHER: link ou caminho em `apresentacao/`]