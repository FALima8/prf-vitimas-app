# Estimativa de vítimas em acidentes nas rodovias federais (PRF 2025)

**Projeto Final (2EE) · Projetos com Aprendizado de Máquina 2026.2 · Universidade de Pernambuco (UPE)**
Fernando de Abreu · Engenharia de Controle e Automação

App publicado: https://prf-vitimas.streamlit.app

Vídeo do app funcionando: [`video/DEMONSTRACAO_APP_FERNANDO.mp4`](video/DEMONSTRACAO_APP_FERNANDO.mp4)

Projeto completo de aprendizado de máquina, da escolha dos dados até uma interface pública.
O ponto de partida são os **72.528 acidentes registrados pela Polícia Rodoviária Federal em 2025**.
O app estima, com o que se sabe na hora em que o acidente é comunicado:

- o **nº de vítimas**: 0, 1, ou 2 ou mais;
- a **gravidade** em 5 classes.

A ideia é **apoiar o despacho de socorro**, ajudando a decidir quantas viaturas e ambulâncias mandar.

---

## Sumário

1. [Contexto e motivação](#1-contexto-e-motivação)
2. [Dados](#2-dados)
3. [Análise exploratória](#3-análise-exploratória)
4. [Pré-processamento](#4-pré-processamento)
5. [Modelagem e avaliação](#5-modelagem-e-avaliação)
6. [Melhorias: o limite está nos dados](#6-melhorias-o-limite-está-nos-dados)
7. [A interface](#7-a-interface)
8. [Como rodar](#8-como-rodar)
9. [Limitações e possíveis melhorias](#9-limitações-e-possíveis-melhorias)
10. [Linha do tempo das entregas](#10-linha-do-tempo-das-entregas)
11. [Arquivos deste repositório](#11-arquivos-deste-repositório)

---

## 1. Contexto e motivação

Em 2025 as rodovias federais tiveram cerca de **199 acidentes por dia** e **6.042 mortes**. Quando um acidente é
comunicado, quem despacha o socorro precisa decidir rápido quanto mandar.

A pergunta do projeto: **com o local, a hora, o tipo de acidente e quantas pessoas e veículos estão envolvidos,
dá para estimar quantas vítimas haverá e qual a gravidade?**

Os dados da PRF foram escolhidos por serem públicos, brasileiros, recentes e reais. Eles trazem os desafios de um
problema de verdade: classes desbalanceadas, colunas que entregam a resposta e categorias com centenas de valores.

---

## 2. Dados

- **Fonte:** [Portal de Dados Abertos da PRF](https://www.gov.br/prf/pt-br/acesso-a-informacao/dados-abertos/dados-abertos-da-prf),
  arquivo *datatran 2025* "agrupado por ocorrência" (`dados/datatran2025.zip`). Cada linha é um acidente.
- **Tamanho:** 72.528 acidentes válidos × 30 colunas. Uma linha foi removida por não ter classificação.
- **Colunas:**
  - tempo: data, dia da semana, hora;
  - local: UF, BR, km, município, latitude, longitude;
  - circunstâncias: tipo, causa, clima, fase do dia, tipo de pista, traçado, uso do solo;
  - contagens: pessoas, veículos, mortos, feridos, ilesos.
- **Leitura:**
  `pd.read_csv(arq, sep=";", encoding="cp1252", decimal=",", keep_default_na=False)`.

**Alvo (gravidade em 5 classes).** Na Entrega 1 o alvo era "fatal × não fatal". Só 7,2% dos acidentes eram fatais
(12,9 para 1), e o modelo aprendia a responder sempre "não fatal". A partir da Entrega 2 o alvo passou a ser a
gravidade pela vítima mais grave e pelo nº de vítimas. Com ele, a maior classe fica só 4,1 vezes maior que a menor.

| Classe | Regra | Acidentes em 2025 |
|---|---|---|
| Sem vítimas | ninguém ferido nem morto | 11.138 (15,4%) |
| Leve único | 1 ferido leve | 30.591 (42,2%) |
| Leve múltiplo | 2+ feridos leves | 10.307 (14,2%) |
| Grave | 1 ferido grave, sem mortos | 13.080 (18,0%) |
| Muito grave | 1+ morto **ou** 2+ feridos graves | 7.412 (10,2%) |

---

## 3. Análise exploratória

- **Pessoas e veículos** são as únicas numéricas com alguma relação com a gravidade (Spearman: pessoas 0,28,
  veículos 0,14). A mediana de pessoas sobe de 2 para 3 nas classes com mais vítimas.
- **Tipo e causa do acidente** são as categóricas mais fortes (V de Cramér corrigido 0,27 e 0,22).
- **Hora:** há picos às 7h e às 18h. De madrugada há menos acidentes, porém mais graves.
- **Outliers** de pessoas e veículos (ônibus, engavetamentos) são reais e mais graves: 24,2% Muito grave contra 8,9%.
  Por isso foram mantidos.
- **Ausentes:** não há células vazias. Os faltantes aparecem como texto ("Ignorado" no clima, 1,4%; "Não Informado"
  no sentido da via) e não são aleatórios. Ficaram como categoria própria.
- **Vazamento:** mortos, feridos, ilesos e ignorados reconstroem o alvo com 100% de acerto. São registrados depois do
  acidente e foram removidos de todos os modelos.
- **Redundância:** UF, regional e delegacia dizem praticamente a mesma coisa (V ≥ 0,97).

---

## 4. Pré-processamento

| Decisão | O que foi feito | Por quê |
|---|---|---|
| Remover 16 colunas | vazamento (mortos, feridos…), identificação, administrativas (regional, delegacia, UOP), localização redundante (UF, município, BR, km) e data | latitude e longitude bastam; mês e data não têm sinal; manter UF/BR/km não mudou o resultado |
| Hora | seno e cosseno | 23h fica perto de 0h |
| Traçado da via | 12 colunas 0/1 (multi-hot) | um acidente pode ter vários traçados no mesmo campo |
| Uso do solo | 0/1 (urbano ou rural) | binária |
| Categóricas | one-hot puro das 7 categóricas | categorias sem ordem; agrupar as raras não mudou o resultado |
| Contagens | log1p + StandardScaler em pessoas e veículos | assimetria de 11,8 para 1,0 sem cortar outliers |
| Coordenadas | StandardScaler | mesma escala para os modelos lineares |
| Ausentes | sem imputação | "Ignorado" vira categoria |
| Sem vazamento entre partes | tudo dentro de um `Pipeline`, ajustado só no treino | evita que o teste influencie o pré-processamento |

O resultado são 26 entradas, que viram **131 features** depois da codificação.

---

## 5. Modelagem e avaliação

- **Divisão:** 70 / 15 / 15, estratificada pela classe, semente 42.
  - **Treino (50.769):** ajusta os modelos e escolhe os hiperparâmetros por validação cruzada de 3 partições.
  - **Validação (10.879):** compara os modelos.
  - **Teste (10.880):** usado uma única vez.
- **Modelos:** Dummy (piso), regressão logística, árvore de decisão, Random Forest e HistGradientBoosting.
- **Métrica principal: F1-macro.** Dá o mesmo peso às 5 classes. A acurácia sozinha engana: responder sempre
  "Leve único" já acerta 42,2%.
- **Desbalanceamento** (boosting, F1-macro na validação): sem tratamento 0,418 · **pesos de classe 0,436** ·
  subamostragem 0,431 · SMOTENC 0,432.
- **Hiperparâmetros:** busca em grade na logística e na árvore; busca aleatória na Random Forest e no boosting.

| Modelo (validação, ajustado) | F1-macro |
|---|---|
| Dummy | 0,119 |
| Árvore de decisão | 0,413 |
| Regressão logística | 0,423 |
| Random Forest | 0,435 |
| **HistGradientBoosting** | **0,436** |

- **Escolhido:** HistGradientBoosting. Empata com a Random Forest e sobreajusta menos.
  No teste: **F1-macro 0,431 e acurácia 45,7%**, contra 42,2% do chute.
- **Sobreajuste:** a árvore sem limite de profundidade fez 1,000 no treino e 0,346 na validação. Limitada, chegou a 0,413.
- **Interpretabilidade** (importância por permutação, queda no F1-macro):
  - pessoas 0,131, veículos 0,075, tipo de acidente 0,072;
  - latitude e longitude 0,018, causa 0,016;
  - o resto fica perto de zero.
- **Onde erra:** "Grave" (1 ferido grave) é a classe mais difícil, com recall de 20%, porque se confunde com
  "Leve único". 73% das previsões caem na classe certa ou na vizinha.

---

## 6. Melhorias: o limite está nos dados

Depois da Entrega 3 houve cerca de 300 execuções para melhorar o resultado:
- variáveis extras;
- 9 normalizações;
- 15 configurações de modelos;
- LightGBM e XGBoost com Optuna;
- ensembles e stacking;
- ajuste da regra de decisão;
- somar os dados de 2024.

O F1-macro das 5 classes foi **de 0,431 a 0,453 no máximo**. Modelos diferentes empatam, então o limite está na
informação que o registro carrega, e não no algoritmo.

Por isso a pergunta mudou, mantendo os mesmos dados e o mesmo modelo (LightGBM). A tabela mostra a acurácia no teste
ao lado do **chute**, que é responder sempre a classe mais comum:

| Pergunta | Chute | Modelo | Ganho |
|---|---|---|---|
| Gravidade em 5 classes | 42,2% | 51,5% | +9,4 p.p. |
| **Nº de vítimas (0 / 1 / 2+)** | **59,8%** | **72,4%** | **+12,5 p.p.** |
| PRF 3 classes (sem vítimas / feridos / fatal) | 77,5% | 80,4% | +2,8 p.p. |
| Grave ou fatal × demais | 71,7% | 75,3% | +3,6 p.p. |
| Com vítimas × sem vítimas | 84,6% | 87,2% | +2,6 p.p. |
| Muito grave × demais | 89,8% | 90,2% | +0,4 p.p. |
| Fatal × não fatal | 92,9% | 93,2% | +0,3 p.p. |

Acurácia alta nem sempre é mérito do modelo: "alguém morreu?" acerta 93,2%, mas o chute já faz 92,9%.
O **nº de vítimas** é a única pergunta acima de 70% com ganho real sobre o chute. Foi ela que virou a pergunta
principal da interface.

---

## 7. A interface

App em **Streamlit**, publicado em **https://prf-vitimas.streamlit.app**.

**Entradas: só o que se sabe na hora da chamada** (o modelo recebe 11 colunas).
- local: UF e município, que dão a coordenada típica, ou a coordenada exata;
- hora (a **fase do dia é calculada pela hora**, a fase mais comum de cada hora em 2025, e não é escolhida no formulário);
- condição do tempo;
- tipo de pista e área (urbana ou rural);
- tipo de acidente;
- pessoas e veículos envolvidos.

A **causa do acidente ficou de fora**, porque a PRF só a define depois. Com essas 11 colunas, a acurácia do nº de vítimas
ficou quase igual à das 26 colunas: 72,3% contra 72,7% na validação.

**O que o app mostra:**
- **duas perguntas**: nº de vítimas e gravidade em 5 classes;
- probabilidade de cada classe e uma indicação de confiança (alta quando a maior probabilidade passa de 60%);
- contribuição de cada variável para a classe prevista (valores SHAP do LightGBM);
- análise de sensibilidade: como as probabilidades mudam ao variar pessoas, veículos ou hora;
- casos do conjunto de teste, com o desfecho real e um botão que os carrega no formulário;
- **regra de decisão fixa, com pesos para as classes raras:** a probabilidade de cada classe é multiplicada por um peso
  que reduz a influência da classe mais comum (1 vítima / Leve único). O app encontra mais acidentes com 2+ vítimas e
  sem vítimas, em troca de um pouco de acurácia. Os pesos foram escolhidos no treino, por validação cruzada, para
  maximizar o F1-macro;
- **regra física:** o nº de vítimas nunca passa do nº de pessoas. Com 1 pessoa, "2+ vítimas" e "Leve múltiplo"
  ficam com probabilidade zero.

**Desempenho no teste (10.880 acidentes):**

| Pergunta · regra | Acurácia | F1-macro |
|---|---|---|
| Nº de vítimas · chute | 59,8% | 0,250 |
| **Nº de vítimas · app (pesos para classes raras)** | **69,6%** | **0,628** |
| Nº de vítimas · referência sem pesos (classe mais provável) | 71,7% | 0,591 |
| Gravidade 5 classes · chute | 42,2% | 0,119 |
| **Gravidade 5 classes · app (pesos para classes raras)** | **46,7%** | **0,432** |
| Gravidade 5 classes · referência sem pesos (classe mais provável) | 50,6% | 0,401 |

**Nº de vítimas:**
- Encontra 82% dos acidentes com 2+ vítimas e 38% dos sem vítimas (sem os pesos seriam 76% e 18%).
- Em 74% dos acidentes a confiança é alta, e nesses casos acerta 76%.

**Gravidade:** com só 11 colunas, o app chega ao mesmo F1-macro da Entrega 3, que usava 26
colunas e tinha 0,431.

---

## 8. Como rodar

**Online:** é só abrir https://prf-vitimas.streamlit.app. Se o app estiver "dormindo", clique no botão para acordá-lo.

**No computador** (Python 3.11 ou mais novo; testado no 3.13):

```bash
git clone https://github.com/FALima8/prf-vitimas-app.git
cd prf-vitimas-app
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py            # abre em http://localhost:8501
```

- Os modelos já vêm treinados em `modelos/`.
- Se a versão do scikit-learn ou do LightGBM instalada for diferente da usada no treino, o app treina os modelos de
  novo sozinho na primeira abertura (cerca de 40 s) e avisa na tela.
- Para treinar do zero e ver as métricas no terminal: `python treinar_modelos.py`.

**Notebook final:** `notebook/PROJETO_FINAL_FERNANDO.ipynb` roda do início ao fim no Google Colab (cerca de 2 minutos)
e baixa os dados deste repositório. Para abrir direto no Colab:
https://colab.research.google.com/github/FALima8/prf-vitimas-app/blob/main/notebook/PROJETO_FINAL_FERNANDO.ipynb

---

## 9. Limitações e possíveis melhorias

**Limitações**
- Os dados são o **registro final** da PRF. Na hora de uma chamada real, o nº de pessoas e o tipo de acidente são
  estimativas, então o desempenho tende a ser um pouco pior.
- Acidentes **sem vítimas** são os mais difíceis de reconhecer e podem estar sub-representados, porque parte deles é
  declarada online pelo próprio motorista.
- **"Grave" quase não se separa de "Leve único"** com essas informações.
- Um ano de dados (2025), só rodovias federais, com divisão aleatória (não por tempo).
- É um trabalho acadêmico e **não substitui o protocolo de despacho**.

**Possíveis melhorias**
- Juntar o **tipo de veículo** (moto, caminhão) e dados dos condutores, que estão nos arquivos da PRF "por pessoa".
- Validar em um período futuro: treinar em 2024–2025 e testar em 2026.
- Calibrar as probabilidades e escolher o limiar de decisão com quem faz o despacho.
- Testar com chamadas reais, em que as entradas chegam incompletas.

---

## 10. Linha do tempo das entregas

| Entrega | Data | Conteúdo |
|---|---|---|
| 1 | 26/10/2026 | Definição do dataset (PRF 2024 + 2025, alvo fatal × não fatal), estatísticas descritivas e trabalhos anteriores |
| 2 | 09/11/2026 | Só 2025; alvo de 5 classes; análise exploratória; pré-processamento e dataset final (131 features) |
| 3 | 16/11/2026 | Divisão 70/15/15; 5 modelos; F1-macro; desbalanceamento; hiperparâmetros; sobreajuste; interpretabilidade |
| Melhorias | 17–23/11/2026 | ~300 execuções; troca da pergunta; "nº de vítimas" com 72,4% contra 59,8% do chute |
| 4 | 27/11/2026 | Interface em Streamlit com 11 colunas de entrada, duas perguntas e regra de decisão com pesos para classes raras; README; vídeo de até 3 minutos |
| Extra | 30/11/2026 | Deploy público no Streamlit Community Cloud |
| Final | 30/11/2026 | Apresentação oral (13 slides) com demonstração ao vivo do app |

---

## 11. Arquivos deste repositório

| Arquivo | Conteúdo |
|---|---|
| `app.py` | a interface (Streamlit) |
| `treinar_modelos.py` | treino dos dois modelos, métricas e tabelas auxiliares |
| `requirements.txt` | bibliotecas |
| `dados/datatran2025.zip` | dados da PRF de 2025 |
| `modelos/modelos_prf2025.joblib` | os dois pipelines treinados, os pesos para classes raras e as versões das bibliotecas |
| `modelos/metricas.json` | métricas de validação e teste |
| `modelos/municipios.csv` | coordenada típica (mediana) de cada município com acidente em 2025 |
| `modelos/exemplos.csv` | os acidentes reais da aba de exemplos (conjunto de teste) |
| `video/DEMONSTRACAO_APP_FERNANDO.mp4` | vídeo da demonstração do app (Entrega 4) |
| `notebook/PROJETO_FINAL_FERNANDO.ipynb` | notebook final consolidado: dados, alvos, comparação de modelos, modelo final (LightGBM + Optuna), regra de decisão, teste e importância das variáveis |
| `apresentacao/APRESENTACAO_FINAL_FERNANDO.pptx` | slides da apresentação final (13 slides, com notas do apresentador) |

**Ferramentas:** Python 3.13 · pandas · scikit-learn 1.9.1 · LightGBM 4.7.0 · Streamlit 1.67 · Altair.

**Trabalhos anteriores consultados:**
- Scholz e Pinheiro (2023, TCC UTFPR): PRF 2017–2022;
- Oliveira e Borges (2023, ERI-GO/SBC): classificação do tipo de acidente;
- projeto aberto *fatal-accident-prediction-br* (GitHub): alvo fatal com dados de 2024.
