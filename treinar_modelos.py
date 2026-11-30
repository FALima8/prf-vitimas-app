"""
Projeto Final (2EE) — Entrega 4 · Treino dos modelos usados na interface.

Treina os dois modelos compactos (11 colunas do formulário) a partir dos dados da PRF de 2025:
  1. nº de vítimas do acidente: 0 / 1 / 2 ou mais;
  2. gravidade em 5 classes (alvo A2 das Entregas 2 e 3).

Mesmo procedimento das entregas anteriores:
  - divisão 70/15/15 estratificada pela gravidade de 5 classes, semente 42 (mesmos acidentes da Entrega 3);
  - pré-processamento (log + padronização, one-hot) ajustado só no treino, dentro do Pipeline;
  - LightGBM com a configuração do Optuna do estudo de melhorias;
  - pesos do modo "priorizar casos raros" escolhidos por validação cruzada de 3 partições DENTRO do treino;
  - teste usado uma única vez, só para as métricas mostradas na aba "Sobre o modelo".

Uso:  python treinar_modelos.py      (cerca de 1 minuto em 2 núcleos)
Gera: modelos/modelos_prf2025.joblib · modelos/metricas.json · modelos/municipios.csv · modelos/exemplos.csv
"""
import json
import os
import platform
import time
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

PASTA = os.path.dirname(os.path.abspath(__file__))
ARQ_DADOS = os.path.join(PASTA, "dados", "datatran2025.zip")
PASTA_MODELOS = os.path.join(PASTA, "modelos")
SEMENTE = 42

# ---------------------------------------------------------------------------------------------
# As 11 colunas do formulário (a hora vira seno e cosseno, por isso o modelo recebe 11 entradas)
# ---------------------------------------------------------------------------------------------
NUM_LOG = ["pessoas", "veiculos"]                  # contagens: log1p + padronização
NUM_PAD = ["latitude", "longitude"]                # coordenadas: padronização
CATEG = ["tipo_acidente", "fase_dia", "condicao_metereologica", "tipo_pista"]   # one-hot
BINAR = ["hora_sin", "hora_cos", "uso_solo"]       # já prontas (−1 a 1 / 0–1)
COLUNAS = NUM_LOG + NUM_PAD + CATEG + BINAR

# Nome de cada variável no formulário (usado no "Por que essa previsão?")
NOME_VARIAVEL = {
    "pessoas": "Pessoas envolvidas", "veiculos": "Veículos envolvidos", "tipo_acidente": "Tipo de acidente",
    "fase_dia": "Fase do dia", "condicao_metereologica": "Condição do tempo", "tipo_pista": "Tipo de pista",
    "uso_solo": "Área urbana", "hora": "Hora", "local": "Local (latitude/longitude)",
}
GRUPO = {"hora_sin": "hora", "hora_cos": "hora", "latitude": "local", "longitude": "local"}

# LightGBM: melhor configuração do Optuna (estudo de melhorias, 17/11/2026)
PARAMS_LGB = {"n_estimators": 400, "learning_rate": 0.04706302839823348, "num_leaves": 29,
              "min_child_samples": 33, "subsample": 0.9296902389154119, "colsample_bytree": 0.3504729657889358,
              "reg_lambda": 2.134691391185558, "reg_alpha": 0.0023075124426306065}

PERGUNTAS = {
    "vitimas": {"titulo": "Nº de vítimas", "classes": ["0 vítimas", "1 vítima", "2 ou mais vítimas"]},
    "gravidade": {"titulo": "Gravidade (5 classes)",
                  "classes": ["Sem vítimas", "Leve único", "Leve múltiplo", "Grave", "Muito grave"]},
}


# ---------------------------------------------------------------------------------------------
# Dados
# ---------------------------------------------------------------------------------------------
def ler_dados(arquivo=ARQ_DADOS):
    d = pd.read_csv(arquivo, sep=";", encoding="cp1252", decimal=",", keep_default_na=False)
    d = d[d["classificacao_acidente"] != "NA"].reset_index(drop=True)   # 1 linha sem classificação
    return d


def criar_alvos(d):
    m, g, l = d["mortos"], d["feridos_graves"], d["feridos_leves"]
    vit = m + g + l
    y_vit = pd.Series(np.select([vit >= 2, vit == 1], [2, 1], default=0), index=d.index, name="vitimas")
    y_grav = pd.Series(np.select([(m > 0) | (g >= 2), g == 1, l >= 2, l == 1], [4, 3, 2, 1], default=0),
                       index=d.index, name="gravidade")
    return {"vitimas": y_vit, "gravidade": y_grav}


def preparar_entradas(d):
    """Converte as colunas da PRF (ou do formulário) nas 11 entradas do modelo."""
    x = pd.DataFrame(index=d.index)
    x["pessoas"] = d["pessoas"].astype(float)
    x["veiculos"] = d["veiculos"].astype(float)
    x["latitude"] = d["latitude"].astype(float)
    x["longitude"] = d["longitude"].astype(float)
    for c in CATEG:
        x[c] = d[c].astype(str)
    hora = pd.to_datetime(d["horario"].astype(str), format="%H:%M:%S").dt.hour
    x["hora_sin"] = np.sin(2 * np.pi * hora / 24)
    x["hora_cos"] = np.cos(2 * np.pi * hora / 24)
    x["uso_solo"] = (d["uso_solo"].astype(str) == "Sim").astype(int)
    return x[COLUNAS]


def dividir(y_grav):
    """Mesmos índices da Entrega 3: 70/15/15 estratificado pela gravidade de 5 classes."""
    idx = np.arange(len(y_grav))
    i_tr, i_tmp = train_test_split(idx, test_size=0.30, stratify=y_grav, random_state=SEMENTE)
    i_va, i_te = train_test_split(i_tmp, test_size=0.50, stratify=y_grav.iloc[i_tmp], random_state=SEMENTE)
    return i_tr, i_va, i_te


# ---------------------------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------------------------
def criar_pipeline():
    pre = ColumnTransformer([
        ("log", Pipeline([("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                          ("padroniza", StandardScaler())]), NUM_LOG),
        ("pad", StandardScaler(), NUM_PAD),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEG),
        ("bin", "passthrough", BINAR),
    ], verbose_feature_names_out=False)
    modelo = lgb.LGBMClassifier(**PARAMS_LGB, random_state=SEMENTE, n_jobs=2, verbose=-1)
    return Pipeline([("pre", pre), ("modelo", modelo)])


def decidir(proba, pesos):
    """Classe escolhida: maior probabilidade multiplicada pelo peso de cada classe."""
    return np.argmax(np.asarray(proba) * np.asarray(pesos), axis=1)


def buscar_pesos(proba, y, grade=np.round(np.arange(0.5, 4.01, 0.1), 2), rodadas=3):
    """Busca coordenada dos pesos por classe que maximizam o F1-macro (só com previsões fora da partição)."""
    k = proba.shape[1]
    w = np.ones(k)
    melhor = f1_score(y, decidir(proba, w), average="macro")
    for _ in range(rodadas):
        for c in range(k):
            for v in grade:
                w2 = w.copy()
                w2[c] = v
                f = f1_score(y, decidir(proba, w2), average="macro")
                if f > melhor + 1e-9:
                    melhor, w = f, w2
    return (w / w.max()).round(3), melhor


def probas_fora_da_particao(x, y):
    """Validação cruzada de 3 partições no treino: cada acidente recebe a probabilidade de um modelo que não o viu."""
    oof = np.zeros((len(y), y.nunique()))
    for tr, va in StratifiedKFold(3, shuffle=True, random_state=SEMENTE).split(x, y):
        p = criar_pipeline().fit(x.iloc[tr], y.iloc[tr])
        oof[va] = p.predict_proba(x.iloc[va])
    return oof


def grupos_das_colunas(pipe):
    """Liga cada coluna transformada (ex.: tipo_acidente_Colisão frontal) à variável do formulário."""
    nomes = pipe.named_steps["pre"].get_feature_names_out()
    grupos = []
    for n in nomes:
        base = next((c for c in CATEG if n.startswith(c + "_")), n)
        grupos.append(GRUPO.get(base, base))
    return list(nomes), grupos


def resumo_metricas(y, pred, proba, classes):
    mx = proba.max(1)
    alta = mx >= 0.6
    return {
        "acuracia": float(accuracy_score(y, pred)),
        "f1_macro": float(f1_score(y, pred, average="macro")),
        "recall": [float(v) for v in recall_score(y, pred, average=None, labels=range(len(classes)), zero_division=0)],
        "precisao": [float(v) for v in precision_score(y, pred, average=None, labels=range(len(classes)), zero_division=0)],
        "matriz": confusion_matrix(y, pred, labels=range(len(classes))).tolist(),
        "confianca_alta_fracao": float(alta.mean()),
        "confianca_alta_acuracia": float(accuracy_score(np.asarray(y)[alta], pred[alta])) if alta.any() else None,
    }


# ---------------------------------------------------------------------------------------------
# Tabelas auxiliares da interface
# ---------------------------------------------------------------------------------------------
def tabela_municipios(d):
    """Coordenada típica (mediana) de cada município nos acidentes de 2025 — o usuário escolhe o município, não digita latitude."""
    t = (d.groupby(["uf", "municipio"]).agg(latitude=("latitude", "median"), longitude=("longitude", "median"),
                                            acidentes=("id", "size")).reset_index())
    return t.sort_values(["uf", "municipio"]).reset_index(drop=True)


def escolher_exemplos(d, x, y, i_te, modelos):
    """Acidentes reais do TESTE para a aba de exemplos (alguns acertos e um erro, tipos variados)."""
    te = d.iloc[i_te].copy()
    xt = x.iloc[i_te]
    pv = modelos["vitimas"]["pipeline"].predict_proba(xt)
    te["prev_vit"] = pv.argmax(1)
    te["real_vit"] = y["vitimas"].iloc[i_te].values
    te["real_grav"] = y["gravidade"].iloc[i_te].values
    te["conf"] = pv.max(1)
    regras = [
        ("Colisão frontal à noite", (te.tipo_acidente == "Colisão frontal") & (te.fase_dia == "Plena Noite")
         & (te.real_vit == 2) & (te.prev_vit == 2)),
        ("Atropelamento de pedestre", (te.tipo_acidente == "Atropelamento de Pedestre") & (te.real_grav == 4)
         & (te.prev_vit == 1)),
        ("Queda de ocupante, 1 pessoa", (te.tipo_acidente == "Queda de ocupante de veículo") & (te.real_vit == 1)
         & (te.prev_vit == 1)),
        ("Acidente sem feridos", (te.real_vit == 0) & (te.prev_vit == 0) & te.pessoas.between(2, 5)),
        ("Saída de pista com chuva", (te.tipo_acidente == "Saída de leito carroçável") & (te.condicao_metereologica == "Chuva")
         & (te.real_vit == 1) & (te.prev_vit == 1)),
        ("Engavetamento", (te.tipo_acidente == "Engavetamento") & (te.real_vit == 2) & (te.prev_vit == 2)),
        ("Erro do modelo: tombamento", (te.tipo_acidente == "Tombamento") & (te.real_vit == 2) & (te.prev_vit == 1)),
    ]
    linhas, ufs = [], set()
    for nome, filtro in regras:
        c = te[filtro].sort_values("conf", ascending=False)
        if len(c):
            # um caso típico (não o mais extremo), de preferência de um estado ainda não usado; PE primeiro
            c = c.iloc[1:] if len(c) > 3 else c
            pref = c[c.uf == "PE"] if (c.uf == "PE").any() and "PE" not in ufs else c[~c.uf.isin(ufs)]
            r = (pref if len(pref) else c).iloc[0]
            ufs.add(r.uf)
            linhas.append({"nome": nome, "uf": r.uf, "municipio": r.municipio, "latitude": r.latitude,
                           "longitude": r.longitude, "horario": r.horario, "pessoas": int(r.pessoas),
                           "veiculos": int(r.veiculos), "tipo_acidente": r.tipo_acidente, "fase_dia": r.fase_dia,
                           "condicao_metereologica": r.condicao_metereologica, "tipo_pista": r.tipo_pista,
                           "uso_solo": r.uso_solo, "mortos": int(r.mortos), "feridos_graves": int(r.feridos_graves),
                           "feridos_leves": int(r.feridos_leves), "ilesos": int(r.ilesos),
                           "data": r.data_inversa, "br": r.br, "km": r.km})
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------------------------
# Treino completo
# ---------------------------------------------------------------------------------------------
def treinar(salvar=True, verbose=True):
    t0 = time.time()
    log = print if verbose else (lambda *a, **k: None)
    d = ler_dados()
    y = criar_alvos(d)
    x = preparar_entradas(d)
    i_tr, i_va, i_te = dividir(y["gravidade"])
    log(f"Dados: {len(d):,} acidentes · treino {len(i_tr):,} · validação {len(i_va):,} · teste {len(i_te):,}")

    modelos, metricas = {}, {}
    for chave, info in PERGUNTAS.items():
        classes = info["classes"]
        ytr, yva, yte = y[chave].iloc[i_tr], y[chave].iloc[i_va], y[chave].iloc[i_te]

        # pesos do modo "priorizar casos raros" — escolhidos só com o treino
        oof = probas_fora_da_particao(x.iloc[i_tr], ytr)
        pesos, f1_cv = buscar_pesos(oof, ytr.values)

        pipe = criar_pipeline().fit(x.iloc[i_tr], ytr)
        nomes, grupos = grupos_das_colunas(pipe)
        modelos[chave] = {"pipeline": pipe, "classes": classes, "titulo": info["titulo"],
                          "pesos_prioridade": pesos.tolist(), "colunas_transformadas": nomes, "grupos": grupos}

        dummy = DummyClassifier(strategy="most_frequent").fit(x.iloc[i_tr], ytr)
        m = {"classes": classes, "pesos_prioridade": pesos.tolist(), "f1_cv_prioridade": float(f1_cv),
             "distribuicao_treino": (ytr.value_counts(normalize=True).sort_index()).round(4).tolist()}
        for parte, xs, ys in [("validacao", x.iloc[i_va], yva), ("teste", x.iloc[i_te], yte)]:
            pr = pipe.predict_proba(xs)
            m[parte] = {
                "equilibrado": resumo_metricas(ys.values, decidir(pr, np.ones(len(classes))), pr, classes),
                "prioridade": resumo_metricas(ys.values, decidir(pr, pesos), pr, classes),
                "dummy": {"acuracia": float(accuracy_score(ys, dummy.predict(xs))),
                          "f1_macro": float(f1_score(ys, dummy.predict(xs), average="macro"))},
            }
        metricas[chave] = m
        log(f"\n[{info['titulo']}] pesos do modo prioridade = {pesos.tolist()}")
        for parte in ["validacao", "teste"]:
            e, p, dm = m[parte]["equilibrado"], m[parte]["prioridade"], m[parte]["dummy"]
            log(f"  {parte:9s} chute: acc {dm['acuracia']:.1%} F1 {dm['f1_macro']:.3f} | "
                f"equilibrado: acc {e['acuracia']:.1%} F1 {e['f1_macro']:.3f} | "
                f"prioridade: acc {p['acuracia']:.1%} F1 {p['f1_macro']:.3f}")
            log(f"            recall por classe (equilibrado) {np.round(e['recall'], 3).tolist()} "
                f"(prioridade) {np.round(p['recall'], 3).tolist()}")

    municipios = tabela_municipios(d)
    exemplos = escolher_exemplos(d, x, y, i_te, modelos)
    opcoes = {c: sorted(d[c].astype(str).unique().tolist()) for c in CATEG}
    pacote = {"modelos": modelos, "opcoes": opcoes, "colunas": COLUNAS, "nome_variavel": NOME_VARIAVEL,
              "versoes": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                          "lightgbm": lgb.__version__, "pandas": pd.__version__, "numpy": np.__version__},
              "n": {"total": len(d), "treino": len(i_tr), "validacao": len(i_va), "teste": len(i_te)}}
    metricas["n"] = pacote["n"]
    metricas["versoes"] = pacote["versoes"]

    if salvar:
        os.makedirs(PASTA_MODELOS, exist_ok=True)
        joblib.dump(pacote, os.path.join(PASTA_MODELOS, "modelos_prf2025.joblib"), compress=3)
        with open(os.path.join(PASTA_MODELOS, "metricas.json"), "w", encoding="utf-8") as f:
            json.dump(metricas, f, ensure_ascii=False, indent=1)
        municipios.to_csv(os.path.join(PASTA_MODELOS, "municipios.csv"), index=False, encoding="utf-8")
        exemplos.to_csv(os.path.join(PASTA_MODELOS, "exemplos.csv"), index=False, encoding="utf-8")
        log(f"\nArquivos gravados em {PASTA_MODELOS} ({time.time() - t0:.0f} s)")
    return pacote, metricas, municipios, exemplos


if __name__ == "__main__":
    treinar()
