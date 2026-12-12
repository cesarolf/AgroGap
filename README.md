# AgroGap

Detecção de falhas de plantio em imagens aéreas de lavouras usando técnicas clássicas de Visão Computacional.

O AgroGap recebe uma imagem de uma lavoura vista de cima, identifica a vegetação e as linhas de plantio, procura espaços vazios que podem indicar falhas e estima a área afetada. O projeto foi desenvolvido como trabalho final da disciplina de Visão Computacional.

> O sistema localiza possíveis falhas de plantio, mas não identifica suas causas, como doenças, compactação do solo, problemas na semeadura ou na germinação.

## Sumário

1. [Como funciona](#como-funciona)
2. [Estrutura do projeto](#estrutura-do-projeto)
3. [Instalação](#instalação)
4. [Como executar](#como-executar)
5. [Saídas](#saídas)
6. [Exemplo de resultado](#exemplo-de-resultado)
7. [Limitações](#limitações)
8. [Melhorias futuras](#melhorias-futuras)
9. [Autores e apresentação](#autores-e-apresentação)

---

## Como funciona

O AgroGap utiliza processamento clássico de imagens, sem redes neurais. O fluxo principal é:

```text
Imagem
  |
  v
Segmentação da vegetação
  |
  v
Alinhamento e identificação das linhas de plantio
  |
  v
Associação dos componentes às linhas
  |
  v
Detecção dos espaços vazios (gaps)
  |
  v
Estimativa das áreas e da porcentagem perdida
```

### 1. Segmentação da vegetação — `src/segmentacao.py`

A segmentação transforma a imagem em uma máscara binária que destaca regiões com características de vegetação.

- **Índice ExG (Excess Green):** calcula `ExG = 2g - r - b` a partir dos canais RGB normalizados pela soma dos três canais.
- **Limiarização de Otsu:** aplica um desfoque gaussiano e utiliza o método de Otsu para definir automaticamente um limiar entre vegetação e fundo.
- **Limpeza da máscara:** utiliza abertura e fechamento morfológicos e remove componentes pequenos com base em uma área mínima e em uma fração da mediana das áreas dos componentes.

O resultado é uma máscara binária usada nas etapas seguintes.

### 2. Alinhamento e identificação das linhas — `src/linhas.py`

A etapa procura a orientação predominante das linhas de plantio e identifica suas posições.

- **Estimativa da inclinação:** testa diferentes ângulos em uma busca inicial mais ampla e, depois, refina a busca em torno do melhor resultado. A escolha considera a variância da soma de pixels por coluna.
- **Rotação da imagem:** amplia o canvas durante a rotação para reduzir o corte de regiões nas bordas.
- **Estimativa do espaçamento:** utiliza a autocorrelação do perfil de projeção da máscara para estimar a distância entre linhas.
- **Localização das linhas:** suaviza o perfil e procura picos para determinar as posições das linhas.
- **Associação dos componentes:** identifica componentes conectados na máscara e associa cada um à linha mais próxima, desde que esteja dentro de uma distância limite.

Os componentes conectados são utilizados como aproximações de plantas. Portanto, o sistema não garante que cada componente corresponda a uma planta individual. Plantas que se tocam podem formar um único componente.

### 3. Detecção de gaps — `src/gaps.py`

A detecção considera o espaço livre entre as bordas dos componentes associados a uma mesma linha, além dos espaços entre as margens da imagem e os componentes mais próximos das extremidades.

Um espaço é classificado como possível gap quando seu comprimento atinge pelo menos `k_vazio` vezes a largura típica de uma planta. O valor padrão é `2.0`.

A largura típica é estimada a partir dos intervalos identificados nas linhas. Esse critério considera o espaço livre entre componentes, em vez de utilizar somente a distância entre centroides. O arquivo também mantém uma função com o critério anterior baseado em centroides, para comparação.

### 4. Estimativa da área — `src/area.py`

A estimativa utiliza o espaçamento entre linhas detectado em pixels e o espaçamento real informado em metros para obter uma escala aproximada de pixels por metro.

- **Área de cada gap:** considera o comprimento atribuído ao espaço detectado e o espaçamento entre linhas.
- **Área cultivada:** estima a área a partir dos comprimentos das linhas identificadas e do espaçamento entre elas.
- **Porcentagem perdida:** corresponde à razão entre a área estimada dos gaps e a área cultivada estimada.

A conversão para metros quadrados depende do espaçamento real informado e da hipótese de que a imagem foi capturada aproximadamente na vertical. Os valores de área devem ser interpretados como estimativas.

### Interface — `app.py`

O projeto também oferece uma interface feita com Streamlit. Ela permite enviar imagens e selecionar uma cultura para utilizar um espaçamento de referência entre linhas. As opções disponíveis incluem soja, milho, feijão-comum, girassol, sorgo granífero e uma opção para outra cultura ou espaçamento desconhecido.

A interface utiliza a função `processar()` de `src/main.py` e apresenta as etapas intermediárias do processamento, como a imagem original, o ExG, a máscara de Otsu, a máscara limpa, a máscara alinhada, as linhas identificadas e o resultado com os gaps.

Quando o espaçamento real não é conhecido, a interface apresenta a porcentagem estimada, sem exibir a conversão de área para metros quadrados.

---

## Estrutura do projeto

```text
AgroGap/
├── README.md
├── requirements.txt
├── app.py
├── src/
│   ├── main.py
│   ├── segmentacao.py
│   ├── linhas.py
│   ├── gaps.py
│   ├── area.py
│   └── utils.py
├── dados/
└── resultados/
```

- `app.py`: interface web em Streamlit.
- `src/main.py`: organiza o pipeline e disponibiliza a função `processar()`, além da execução pela linha de comando.
- `src/segmentacao.py`: cálculo do ExG, limiarização e limpeza da máscara.
- `src/linhas.py`: alinhamento da imagem, identificação das linhas e associação dos componentes.
- `src/gaps.py`: identificação dos espaços vazios que podem representar falhas.
- `src/area.py`: cálculo das estimativas de área.
- `src/utils.py`: funções auxiliares para diretórios, redimensionamento, conversão de cores, salvamento e montagem de painéis.
- `dados/`: imagens utilizadas como entrada.
- `resultados/`: arquivos gerados durante o processamento.

## Instalação

Requisitos:

- Python 3.10 ou superior.
- As bibliotecas listadas em `requirements.txt`:
  - `opencv-python`
  - `numpy`
  - `scipy`
  - `matplotlib`
  - `pillow`
  - `streamlit`

Clone o repositório:

```bash
git clone https://github.com/cesarolf/AgroGap.git
cd AgroGap
```

Crie e ative um ambiente virtual:

```bash
python -m venv venv
```

No Windows (PowerShell):

```powershell
.\venv\Scripts\Activate.ps1
```

No Linux ou macOS:

```bash
source venv/bin/activate
```

Instale as dependências:

```bash
pip install -r requirements.txt
```

No PowerShell, caso a ativação do ambiente seja bloqueada pela política de execução, pode ser necessário executar:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## Como executar

### Interface web

Na raiz do projeto, execute:

```bash
streamlit run app.py
```

Depois, abra o endereço indicado pelo Streamlit no navegador, envie uma ou mais imagens e selecione a cultura correspondente. A escolha da cultura fornece o espaçamento de referência utilizado na estimativa da escala e das áreas.

### Linha de comando

Para processar todas as imagens encontradas em `dados/`, incluindo subpastas:

```bash
python src/main.py
```

Para processar uma imagem específica:

```bash
python src/main.py dados/foto.jpeg
```

Para processar uma pasta:

```bash
python src/main.py dados/gaps_originais
```

Se o caminho tiver espaços, utilize aspas:

```bash
python src/main.py "dados/pasta/foto 1.png"
```

Também é possível informar o espaçamento real entre linhas:

```bash
python src/main.py --espacamento 0.45
```

### Parâmetros disponíveis

| Parâmetro | Padrão | Descrição |
|---|---:|---|
| `--espacamento` | `0.5` | Espaçamento real entre linhas, em metros, utilizado na conversão de pixels para metros. |
| `--k-vazio` | `2.0` | Fator aplicado à largura típica da planta para classificar um espaço vazio como possível gap. |
| `--abertura` | `5` | Tamanho do kernel da abertura morfológica. |
| `--area-min` | `60` | Área mínima, em pixels, para considerar um componente na máscara. |
| `--fracao-min` | `0.3` | Fração mínima da mediana das áreas dos componentes usada na filtragem. |
| `--mostrar` | desativado | Abre uma janela com o painel de processamento de cada imagem. |

O parâmetro `--espacamento` influencia os valores de área em metros quadrados. Uma informação incorreta pode alterar essas estimativas; a porcentagem calculada a partir das áreas em pixels não depende da conversão para metros.

## Saídas

Os resultados são salvos no diretório `resultados/`:

- **`<nome>_gaps.png`:** imagem original com os possíveis gaps destacados em vermelho e um resumo do processamento.
- **`<nome>_painel.png`:** painel com etapas do processamento e resultado.
- **`resumo.csv`:** resumo por imagem, com informações como quantidade de linhas, componentes associados, gaps e estimativas de área.

As informações principais também são exibidas no terminal durante a execução.

## Exemplo de resultado

A imagem abaixo mostra um exemplo de saída do AgroGap. Os trechos destacados em vermelho representam os espaços classificados pelo sistema como possíveis falhas de plantio.

![Exemplo de resultado do AgroGap](resultados/gaps_originais__DSC02058_gaps.png)

## Limitações

- **Componentes conectados não equivalem necessariamente a plantas individuais:** plantas próximas ou que se tocam podem ser agrupadas em um único componente.
- **Linhas predominantemente retas:** a estimativa de orientação considera linhas aproximadamente retas e paralelas. Plantios em curvas podem prejudicar a identificação.
- **Linhas completamente sem vegetação:** como a identificação das linhas depende da máscara de vegetação, uma linha inteira sem componentes pode não ser encontrada.
- **Vegetação espontânea:** ervas daninhas também podem apresentar características de cor semelhantes às plantas cultivadas e interferir na segmentação.
- **Estágio da cultura:** quando as copas crescem e se sobrepõem, pode ficar mais difícil distinguir plantas e linhas.
- **Iluminação e sombras:** variações intensas de iluminação, sombras e solo esverdeado podem afetar o ExG e a limiarização de Otsu.
- **Estimativa de escala e área:** os valores em metros dependem do espaçamento real informado e da hipótese de uma imagem aproximadamente ortogonal. Não substituem medições georreferenciadas.
- **Margens da imagem:** os espaços entre a margem da foto e a primeira ou última planta também são avaliados. Se a linha terminar naturalmente dentro da imagem, esse espaço pode ser classificado como gap.
- **Limiar de detecção:** o parâmetro `--k-vazio` influencia a quantidade de espaços classificados. O valor padrão pode precisar de ajuste conforme a cultura, o estágio e as condições da imagem.

## Melhorias futuras

- Separar componentes que representam mais de uma planta.
- Melhorar a identificação de linhas curvas ou com variação de direção.
- Investigar estratégias para identificar linhas inteiras ausentes.
- Avaliar o uso de modelos de aprendizado profundo para auxiliar a identificação de plantas.
- Trabalhar com ortomosaicos georreferenciados para estimativas de área mais precisas.
- Considerar características da cultura e do estágio de desenvolvimento na definição dos critérios de detecção.

## Autores e apresentação

- César Oliveira [@cesarolf](https://github.com/cesarolf)
- Eduarda Campos [@eduardaccampos](https://github.com/eduardaccampos)

[Vídeo de apresentação do projeto](https://drive.google.com/file/d/1iMDAe6V7X3L5779osz6BNEa-l9jprBn6/view?usp=drive_link)
