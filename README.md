# Quantas vítimas esperar? — Interface do modelo (Entrega 4)

Projeto Final (2EE) · Projetos com Aprendizado de Máquina 2026.2 · UPE · Fernando de Abreu

App em **Streamlit** que usa dois modelos treinados com os **72.528 acidentes registrados pela PRF em 2025**.
Você informa o que se sabe na hora da chamada de um acidente em rodovia federal, e o app estima:

- o **nº de vítimas**: 0, 1, ou 2 ou mais;
- a **gravidade em 5 classes** das Entregas 2 e 3: sem vítimas, leve único, leve múltiplo, grave, muito grave.

A ideia é **apoiar o despacho de socorro**, ajudando a decidir quantas viaturas e ambulâncias mandar.

---

## Como rodar

Precisa do **Python 3.11 ou mais novo** (testado no 3.13).

```bash
# 1. entrar na pasta
cd entrega_4

# 2. (opcional) criar um ambiente virtual
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/Mac

# 3. instalar as bibliotecas
pip install -r requirements.txt

# 4. abrir o app (abre sozinho no navegador, em http://localhost:8501)
streamlit run app.py
```

Os modelos já vêm treinados em `modelos/`. Se a versão do scikit-learn ou do LightGBM instalada for diferente
da usada no treino, o app **treina os modelos de novo sozinho** na primeira abertura (cerca de 40 s) e avisa na tela.

Para treinar do zero e ver as métricas no terminal: `python treinar_modelos.py`.

---

## Como usar

**1. Preencha a barra lateral.** São 11 informações:

| Campo | O que é |
|---|---|
| Estado e município | Local do acidente. O app usa a coordenada típica do município. Para usar a coordenada exata, marque "Informar coordenadas exatas" |
| Hora | Hora do acidente. A fase do dia muda sozinha, mas pode ser ajustada |
| Fase do dia | Amanhecer, pleno dia, anoitecer ou plena noite |
| Condição do tempo | Céu claro, chuva, nublado, neblina etc. |
| Tipo de pista | Simples (uma faixa por sentido), dupla ou múltipla |
| Área | Rural ou urbana |
| Tipo de acidente | Colisão frontal, traseira, atropelamento, tombamento etc. (17 tipos da PRF) |
| Pessoas | Todas as pessoas envolvidas, feridas ou não |
| Veículos | Nº de veículos envolvidos |

**2. Escolha o modo de decisão.**
- **Equilibrado:** escolhe a classe mais provável. É o modo que acerta mais no total.
- **Priorizar casos raros:** tira peso da classe mais comum (1 vítima / Leve único). Assim encontra mais acidentes
  com 2+ vítimas, sem vítimas ou graves, em troca de mais alarmes falsos. Os pesos foram escolhidos no treino,
  por validação cruzada, para maximizar o F1-macro.

**3. Leia o resultado.** As abas **Nº de vítimas** e **Gravidade (5 classes)** mostram:
- a classe prevista e a probabilidade de cada classe;
- um aviso de **confiança**: alta quando a maior probabilidade passa de 60%;
- **Por que essa previsão?**: os campos que mais empurraram o resultado (valores SHAP do LightGBM);
- **E se?**: como as probabilidades mudam ao variar o nº de pessoas, o nº de veículos ou a hora.

A aba **Exemplos reais** traz acidentes do conjunto de teste, com o que aconteceu de verdade e um botão que preenche
o formulário com cada um deles. A aba **Sobre o modelo** mostra as métricas, a matriz de confusão e as limitações.

**Regra física:** o nº de vítimas nunca passa do nº de pessoas. Por isso, com 1 pessoa, "2 ou mais vítimas" e
"Leve múltiplo" têm probabilidade zero.

---

## Desempenho no teste (10.880 acidentes nunca vistos no treino)

| Pergunta | Modelo | Acurácia | F1-macro |
|---|---|---|---|
| Nº de vítimas | Chute (sempre "1 vítima") | 59,8% | 0,250 |
| Nº de vítimas | **Equilibrado** | **71,7%** | 0,591 |
| Nº de vítimas | Priorizar casos raros | 69,6% | **0,628** |
| Gravidade (5 classes) | Chute (sempre "Leve único") | 42,2% | 0,119 |
| Gravidade (5 classes) | Equilibrado | 50,6% | 0,401 |
| Gravidade (5 classes) | Priorizar casos raros | 46,7% | 0,432 |

- Nº de vítimas, modo equilibrado: encontra 76% dos acidentes com 2+ vítimas. No modo priorizar casos raros,
  encontra 82%, e a classe "0 vítimas" sobe de 18% para 38%.
- Quando a confiança é alta (74% dos acidentes), o modelo de nº de vítimas acerta 78%.
- Com só 11 campos, o modelo de 5 classes no modo priorizar casos raros chega ao mesmo F1-macro da Entrega 3,
  que usava 26 colunas e tinha 0,431.

---

## Como os modelos foram feitos

- **Dados:** Portal de Dados Abertos da PRF, *datatran 2025*, agrupado por ocorrência (`dados/datatran2025.zip`).
- **Entradas (11 colunas):** pessoas, veículos, latitude, longitude, tipo de acidente, fase do dia,
  condição do tempo, tipo de pista, uso do solo e a hora, que entra como seno e cosseno.
  A **causa do acidente ficou de fora** porque é definida depois, pela PRF. Ela não existe na hora da chamada.
- **Divisão:** 70/15/15, estratificada pela gravidade, semente 42. São os mesmos acidentes da Entrega 3.
- **Pré-processamento:** fica dentro do pipeline e é ajustado só no treino: log e padronização nas contagens,
  padronização nas coordenadas, one-hot nas categorias.
- **Modelo:** LightGBM com a configuração encontrada pelo Optuna no estudo de melhorias.
- **Teste:** usado uma única vez, para a tabela acima.

---

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `app.py` | a interface (Streamlit) |
| `treinar_modelos.py` | treino dos dois modelos, métricas e tabelas auxiliares |
| `requirements.txt` | bibliotecas |
| `dados/datatran2025.zip` | dados da PRF de 2025 |
| `modelos/modelos_prf2025.joblib` | os dois pipelines treinados, pesos do modo prioridade e versões das bibliotecas |
| `modelos/metricas.json` | métricas de validação e teste |
| `modelos/municipios.csv` | coordenada típica (mediana) de cada município com acidente em 2025 |
| `modelos/exemplos.csv` | os acidentes reais da aba de exemplos (conjunto de teste) |
| `ROTEIRO_VIDEO.md` | roteiro do vídeo de até 3 minutos |

---

## Limitações

- Os dados são o **registro final** da PRF. Na hora da chamada, o nº de pessoas e o tipo de acidente são estimativas.
- Acidentes **sem vítimas** são os mais difíceis de reconhecer e podem estar sub-representados, porque parte deles
  é declarada online pelo próprio motorista.
- **"Grave" quase não se separa de "Leve único"** com essas informações.
- Os dados cobrem um ano (2025) e só rodovias federais. É um trabalho acadêmico e não substitui o protocolo de despacho.
