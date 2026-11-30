"""
Projeto Final (2EE) — Entrega 4 · Interface de uso do modelo
Fernando de Abreu · Projetos com Aprendizado de Máquina 2026.2 · UPE

Rodar:  streamlit run app.py
"""
import datetime as dt
import json
import os

import altair as alt
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

from treinar_modelos import PASTA_MODELOS, decidir, preparar_entradas, treinar

st.set_page_config(page_title="Quantas vítimas esperar? · PRF 2025", page_icon="🚑", layout="wide")

st.markdown("""
<style>
.cartao {border-radius: 12px; padding: 18px 22px; margin-bottom: 8px; border: 1px solid rgba(128,128,128,.25);}
.cartao .rotulo {font-size: .85rem; opacity: .75; margin-bottom: 2px;}
.cartao .classe {font-size: 2.0rem; font-weight: 700; line-height: 1.15;}
.cartao .detalhe {font-size: .95rem; opacity: .85; margin-top: 6px;}
</style>
""", unsafe_allow_html=True)

# Cor de cada classe (da menos para a mais grave)
CORES = {
    "vitimas": ["#4C9F70", "#E0A400", "#C8423B"],
    "gravidade": ["#4C9F70", "#9DBF3C", "#E0A400", "#E06B2D", "#C8423B"],
}
LIMIAR_CONFIANCA = 0.6


# ---------------------------------------------------------------------------------------------
# Carregamento (se o modelo salvo for de outra versão das bibliotecas, treina de novo: ~40 s)
# ---------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Carregando os modelos…")
def carregar():
    arq = os.path.join(PASTA_MODELOS, "modelos_prf2025.joblib")
    retreinado = False
    try:
        pacote = joblib.load(arq)
        v = pacote["versoes"]
        if v["scikit-learn"] != sklearn.__version__ or v["lightgbm"] != lgb.__version__:
            raise RuntimeError("versões diferentes")
        with open(os.path.join(PASTA_MODELOS, "metricas.json"), encoding="utf-8") as f:
            metricas = json.load(f)
        municipios = pd.read_csv(os.path.join(PASTA_MODELOS, "municipios.csv"))
        exemplos = pd.read_csv(os.path.join(PASTA_MODELOS, "exemplos.csv"))
    except Exception:
        pacote, metricas, municipios, exemplos = treinar(salvar=True, verbose=False)
        retreinado = True
    return pacote, metricas, municipios, exemplos, retreinado


pacote, METRICAS, MUNICIPIOS, EXEMPLOS, RETREINADO = carregar()
OPCOES = pacote["opcoes"]
NOME_VAR = pacote["nome_variavel"]


def fase_sugerida(hora):
    """Fase do dia mais comum em cada hora nos dados de 2025."""
    if hora == 5:
        return "Amanhecer"
    if 6 <= hora <= 16:
        return "Pleno dia"
    if hora == 17:
        return "Anoitecer"
    return "Plena Noite"


def nome_cidade(t):
    """RECIFE → Recife · LARANJEIRAS DO SUL → Laranjeiras do Sul."""
    minusc = {"da", "de", "do", "das", "dos", "e"}
    return " ".join(p.lower() if i and p.lower() in minusc else p.capitalize() for i, p in enumerate(str(t).split()))


def fmt_pct(v, casas=0):
    return f"{v:.{casas}%}".replace(".", ",")


def fmt_num(v, casas=3):
    return f"{v:.{casas}f}".replace(".", ",")


# ---------------------------------------------------------------------------------------------
# Estado inicial do formulário
# ---------------------------------------------------------------------------------------------
PADRAO = {"uf": "PE", "municipio": "RECIFE", "coord_exata": False, "hora": dt.time(18, 30),
          "fase_dia": "Plena Noite", "pessoas": 3, "veiculos": 2, "tipo_acidente": "Colisão frontal",
          "condicao_metereologica": "Céu Claro", "tipo_pista": "Simples", "area": "Rural",
          "modo": "Equilibrado", "exemplo_ativo": None}
for k, v in PADRAO.items():
    st.session_state.setdefault(k, v)


CAMPOS = ["uf", "municipio", "lat", "lon", "hora", "fase_dia", "pessoas", "veiculos", "tipo_acidente",
          "condicao_metereologica", "tipo_pista", "area"]


def ao_mudar_hora():
    st.session_state["fase_dia"] = fase_sugerida(st.session_state["hora"].hour)


def ao_mudar_local():
    st.session_state["coord_exata"] = False
    st.session_state["exemplo_ativo"] = None


def usar_exemplo(i):
    r = EXEMPLOS.iloc[i]
    h, m, _ = map(int, str(r.horario).split(":"))
    st.session_state.update({
        "uf": r.uf, "municipio": r.municipio, "coord_exata": True, "lat": float(r.latitude),
        "lon": float(r.longitude), "hora": dt.time(h, m), "fase_dia": r.fase_dia, "pessoas": int(r.pessoas),
        "veiculos": int(r.veiculos), "tipo_acidente": r.tipo_acidente,
        "condicao_metereologica": r.condicao_metereologica, "tipo_pista": r.tipo_pista,
        "area": "Urbana" if r.uso_solo == "Sim" else "Rural", "exemplo_ativo": i,
    })
    st.session_state["exemplo_campos"] = {k: st.session_state[k] for k in CAMPOS}


def restaurar_padrao():
    st.session_state.update(PADRAO)


# ---------------------------------------------------------------------------------------------
# Barra lateral: dados do acidente
# ---------------------------------------------------------------------------------------------
with st.sidebar:
    st.header("Dados do acidente")
    st.caption("O que um atendente sabe na hora da chamada.")

    st.subheader("Onde e quando", divider="gray")
    ufs = sorted(MUNICIPIOS.uf.unique())
    st.selectbox("Estado (UF)", ufs, key="uf", on_change=ao_mudar_local)
    lista_mun = MUNICIPIOS.loc[MUNICIPIOS.uf == st.session_state["uf"], "municipio"].tolist()
    if st.session_state["municipio"] not in lista_mun:
        st.session_state["municipio"] = lista_mun[0]
    st.selectbox("Município", lista_mun, key="municipio", on_change=ao_mudar_local,
                 help="Só aparecem municípios com acidente em rodovia federal em 2025.")
    mun = MUNICIPIOS[(MUNICIPIOS.uf == st.session_state["uf"]) & (MUNICIPIOS.municipio == st.session_state["municipio"])].iloc[0]
    st.checkbox("Informar coordenadas exatas", key="coord_exata")
    if st.session_state["coord_exata"]:
        st.session_state.setdefault("lat", float(mun.latitude))
        st.session_state.setdefault("lon", float(mun.longitude))
        c1, c2 = st.columns(2)
        c1.number_input("Latitude", -34.0, 5.5, key="lat", format="%.5f", step=0.01)
        c2.number_input("Longitude", -74.0, -32.0, key="lon", format="%.5f", step=0.01)
        lat, lon = st.session_state["lat"], st.session_state["lon"]
    else:
        lat, lon = float(mun.latitude), float(mun.longitude)
        st.session_state["lat"], st.session_state["lon"] = lat, lon
        st.caption(f"Coordenada típica do município: {fmt_num(lat, 3)}, {fmt_num(lon, 3)}")

    st.time_input("Hora", key="hora", step=dt.timedelta(minutes=15), on_change=ao_mudar_hora)
    st.selectbox("Fase do dia", OPCOES["fase_dia"], key="fase_dia",
                 help="Muda sozinha quando você troca a hora; pode ser ajustada.")
    st.selectbox("Condição do tempo", OPCOES["condicao_metereologica"], key="condicao_metereologica")

    st.subheader("A via", divider="gray")
    st.radio("Tipo de pista", OPCOES["tipo_pista"], key="tipo_pista", horizontal=True,
             help="Simples = uma faixa por sentido · Dupla = duas · Múltipla = mais de duas.")
    st.radio("Área", ["Rural", "Urbana"], key="area", horizontal=True)

    st.subheader("O acidente", divider="gray")
    st.selectbox("Tipo de acidente", OPCOES["tipo_acidente"], key="tipo_acidente")
    c1, c2 = st.columns(2)
    c1.number_input("Pessoas", 1, 100, key="pessoas", step=1,
                    help="Todas as pessoas nos veículos e pedestres, feridas ou não.")
    c2.number_input("Veículos", 1, 80, key="veiculos", step=1)

    st.subheader("Como decidir", divider="gray")
    st.radio("Modo de decisão", ["Equilibrado", "Priorizar casos raros"], key="modo",
             help="Equilibrado: escolhe a classe mais provável (acerta mais no total). "
                  "Priorizar casos raros: tira peso da classe mais comum (1 vítima / Leve único) — encontra mais "
                  "acidentes com 2+ vítimas, sem vítimas e graves, em troca de mais alarmes falsos. "
                  "Os pesos foram escolhidos no treino para maximizar o F1-macro.")
    st.button("Limpar formulário", on_click=restaurar_padrao, width="stretch")

entrada = pd.DataFrame([{
    "pessoas": st.session_state["pessoas"], "veiculos": st.session_state["veiculos"], "latitude": lat, "longitude": lon,
    "tipo_acidente": st.session_state["tipo_acidente"], "fase_dia": st.session_state["fase_dia"],
    "condicao_metereologica": st.session_state["condicao_metereologica"], "tipo_pista": st.session_state["tipo_pista"],
    "horario": st.session_state["hora"].strftime("%H:%M:%S"),
    "uso_solo": "Sim" if st.session_state["area"] == "Urbana" else "Não",
}])
PRIORIDADE = st.session_state["modo"] == "Priorizar casos raros"


# ---------------------------------------------------------------------------------------------
# Previsão
# ---------------------------------------------------------------------------------------------
def probabilidades(chave, df):
    """Probabilidades do modelo, com a regra física: com 1 pessoa não existem 2+ vítimas nem 'Leve múltiplo'."""
    pr = pacote["modelos"][chave]["pipeline"].predict_proba(preparar_entradas(df))
    impossivel = df["pessoas"].to_numpy() == 1
    if impossivel.any():
        pr[impossivel, 2] = 0.0   # classe 2 = "2 ou mais vítimas" / "Leve múltiplo"
        pr[impossivel] = pr[impossivel] / pr[impossivel].sum(1, keepdims=True)
    return pr


def pesos(chave, prioridade):
    m = pacote["modelos"][chave]
    return np.array(m["pesos_prioridade"]) if prioridade else np.ones(len(m["classes"]))


def prever(chave, df, prioridade):
    pr = probabilidades(chave, df)
    return pr, decidir(pr, pesos(chave, prioridade))


def contribuicoes(chave, df, classe):
    """Valores SHAP do LightGBM (pred_contrib) somados por variável do formulário, para a classe indicada."""
    m = pacote["modelos"][chave]
    pipe = m["pipeline"]
    xt = pipe.named_steps["pre"].transform(preparar_entradas(df))
    c = pipe.named_steps["modelo"].predict(xt, pred_contrib=True)
    k, f = len(m["classes"]), len(m["grupos"])
    c = np.asarray(c).reshape(k, f + 1)[classe, :f]
    s = pd.Series(c).groupby(pd.Series(m["grupos"])).sum()
    return s.reindex(s.abs().sort_values(ascending=False).index)


def valor_legivel(grupo, df):
    r = df.iloc[0]
    if grupo == "hora":
        return r.horario[:5]
    if grupo == "local":
        return f"{nome_cidade(st.session_state['municipio'])}/{st.session_state['uf']}"
    if grupo == "uso_solo":
        return "urbana" if r.uso_solo == "Sim" else "rural"
    return str(int(r[grupo])) if grupo in ("pessoas", "veiculos") else str(r[grupo])


def grafico_probabilidades(chave, pr, escolhida):
    classes = pacote["modelos"][chave]["classes"]
    dados = pd.DataFrame({"Classe": classes, "Probabilidade": pr, "Escolhida": [i == escolhida for i in range(len(classes))],
                          "Texto": [fmt_pct(p) for p in pr], "ordem": range(len(classes))})
    base = alt.Chart(dados).encode(
        y=alt.Y("Classe:N", sort=classes, title=None, axis=alt.Axis(labelFontSize=13, labelLimit=200)),
        x=alt.X("Probabilidade:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", title=None)))
    barras = base.mark_bar(cornerRadiusEnd=4, height=26).encode(
        color=alt.Color("Classe:N", scale=alt.Scale(domain=classes, range=CORES[chave]), legend=None),
        opacity=alt.condition("datum.Escolhida", alt.value(1.0), alt.value(0.45)),
        tooltip=[alt.Tooltip("Classe:N"), alt.Tooltip("Probabilidade:Q", format=".1%")])
    texto = base.mark_text(align="left", dx=5, fontSize=13).encode(text="Texto:N")
    return (barras + texto).properties(height=46 * len(classes) + 10)


def grafico_contribuicoes(chave, df, classe):
    s = contribuicoes(chave, df, classe).head(6)
    dados = pd.DataFrame({
        "Variável": [f"{NOME_VAR[g]}: {valor_legivel(g, df)}" for g in s.index],
        "Efeito": s.values,
        "Sentido": ["aumenta" if v > 0 else "diminui" for v in s.values],
    })
    return alt.Chart(dados).mark_bar(cornerRadius=3).encode(
        y=alt.Y("Variável:N", sort=None, title=None, scale=alt.Scale(paddingInner=0.35),
                axis=alt.Axis(labelLimit=320, labelFontSize=12)),
        x=alt.X("Efeito:Q", title="← diminui a chance · aumenta a chance →"),
        color=alt.Color("Sentido:N", scale=alt.Scale(domain=["aumenta", "diminui"], range=["#C8423B", "#4C78A8"]),
                        legend=None),
        tooltip=["Variável", "Sentido", alt.Tooltip("Efeito:Q", format=".2f")],
    ).properties(height=44 * len(dados) + 20)


def grafico_e_se(chave, df, variavel):
    classes = pacote["modelos"][chave]["classes"]
    if variavel == "Pessoas envolvidas":
        valores = list(range(1, 13))
        lote = pd.concat([df.assign(pessoas=v) for v in valores], ignore_index=True)
        atual, eixo = int(df.pessoas.iloc[0]), "Pessoas envolvidas"
    elif variavel == "Veículos":
        valores = list(range(1, 9))
        lote = pd.concat([df.assign(veiculos=v) for v in valores], ignore_index=True)
        atual, eixo = int(df.veiculos.iloc[0]), "Veículos"
    else:
        valores = list(range(24))
        lote = pd.concat([df.assign(horario=f"{h:02d}:00:00", fase_dia=fase_sugerida(h)) for h in valores],
                         ignore_index=True)
        atual, eixo = int(df.horario.iloc[0][:2]), "Hora do dia (fase do dia ajustada junto)"
    pr = probabilidades(chave, lote)
    longo = pd.DataFrame(pr, columns=classes).assign(x=valores).melt("x", var_name="Classe", value_name="Probabilidade")
    linhas = alt.Chart(longo).mark_line(point=True, strokeWidth=2.5).encode(
        x=alt.X("x:O", title=eixo, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Probabilidade:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Classe:N", sort=classes, scale=alt.Scale(domain=classes, range=CORES[chave]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["x", "Classe", alt.Tooltip("Probabilidade:Q", format=".1%")])
    regra = alt.Chart(pd.DataFrame({"x": [atual]})).mark_rule(strokeDash=[4, 4], color="gray").encode(x="x:O")
    return (linhas + regra).properties(height=300)


def mostrar_pergunta(chave):
    m = pacote["modelos"][chave]
    classes = m["classes"]
    pr, cl = prever(chave, entrada, PRIORIDADE)
    pr, cl = pr[0], int(cl[0])
    mais_provavel = int(np.argmax(pr))
    mt = METRICAS[chave]["teste"]["prioridade" if PRIORIDADE else "equilibrado"]

    col1, col2 = st.columns([5, 7], gap="large")
    with col1:
        cor = CORES[chave][cl]
        st.markdown(f"""
        <div class="cartao" style="border-left: 8px solid {cor};">
          <div class="rotulo">Previsão do modelo{' · modo priorizar casos raros' if PRIORIDADE else ''}</div>
          <div class="classe" style="color:{cor};">{classes[cl]}</div>
          <div class="detalhe">Probabilidade: <b>{fmt_pct(pr[cl])}</b></div>
        </div>""", unsafe_allow_html=True)
        if pr.max() >= LIMIAR_CONFIANCA:
            st.success(f"**Confiança alta** (maior probabilidade ≥ {fmt_pct(LIMIAR_CONFIANCA)}). No teste, nesses casos "
                       f"o modelo acertou {fmt_pct(mt['confianca_alta_acuracia'])}.", icon="✅")
        else:
            st.warning(f"**Confiança baixa**: as classes estão próximas (maior probabilidade "
                       f"{fmt_pct(pr.max())}). Trate como indicação, não como resposta.", icon="⚠️")
        if cl != mais_provavel:
            st.info(f"No modo equilibrado a resposta seria **{classes[mais_provavel]}**. O modo priorizar casos raros "
                    f"tira peso da classe mais comum.", icon="ℹ️")
        if int(entrada.pessoas.iloc[0]) == 1:
            st.caption(f"Com 1 pessoa envolvida, “{classes[2]}” é impossível: a probabilidade dessa classe foi zerada.")

    with col2:
        st.markdown("**Probabilidade de cada classe**")
        st.altair_chart(grafico_probabilidades(chave, pr, cl), width="stretch")

    col3, col4 = st.columns(2, gap="large")
    with col3:
        st.markdown(f"**Por que essa previsão?** Variáveis que mais pesaram para “{classes[cl]}”")
        st.altair_chart(grafico_contribuicoes(chave, entrada, cl), width="stretch")
        st.caption("Valores SHAP do LightGBM (escala log-odds), somados por campo do formulário.")
    with col4:
        st.markdown("**E se?** Mudando um campo e mantendo o resto")
        var = st.radio("Variar", ["Pessoas envolvidas", "Veículos", "Hora do dia"], horizontal=True,
                       key=f"e_se_{chave}", label_visibility="collapsed")
        st.altair_chart(grafico_e_se(chave, entrada, var), width="stretch")
        st.caption("A linha tracejada marca o valor atual do formulário.")


# ---------------------------------------------------------------------------------------------
# Página
# ---------------------------------------------------------------------------------------------
st.title("🚑 Quantas vítimas esperar?")
TOTAL = f"{pacote['n']['total']:,}".replace(",", ".")
st.markdown(f"Apoio ao despacho de socorro em rodovias federais. Preencha à esquerda o que se sabe no momento "
            f"da chamada e o modelo estima **quantas vítimas** e **qual a gravidade** esperada. "
            f"Treinado com {TOTAL} acidentes registrados pela PRF em 2025.")
if RETREINADO:
    st.info("Os modelos foram treinados agora porque o arquivo salvo era de outra versão das bibliotecas.", icon="🔄")
if st.session_state["exemplo_ativo"] is not None and any(
        st.session_state.get(k) != v for k, v in st.session_state.get("exemplo_campos", {}).items()):
    st.session_state["exemplo_ativo"] = None
if st.session_state["exemplo_ativo"] is not None:
    ex = EXEMPLOS.iloc[st.session_state["exemplo_ativo"]]
    st.info(f"Formulário preenchido com o exemplo real **{ex['nome']}** "
            f"({nome_cidade(ex.municipio)}/{ex.uf}). O desfecho real está na aba “Exemplos reais”.", icon="📋")

aba_vit, aba_grav, aba_ex, aba_sobre = st.tabs(["Nº de vítimas", "Gravidade (5 classes)", "Exemplos reais", "Sobre o modelo"])

with aba_vit:
    mostrar_pergunta("vitimas")

with aba_grav:
    st.caption("Mesmo formulário, outra pergunta: a gravidade das Entregas 2 e 3. **Sem vítimas** · **Leve único** "
               "(1 ferido leve) · **Leve múltiplo** (2+ feridos leves) · **Grave** (1 ferido grave) · "
               "**Muito grave** (1+ morto ou 2+ feridos graves).")
    mostrar_pergunta("gravidade")

with aba_ex:
    st.markdown("Acidentes reais do **conjunto de teste** (o modelo nunca os viu no treino). "
                "A previsão abaixo usa as coordenadas exatas e o modo de decisão escolhido na barra lateral.")
    lote = EXEMPLOS.copy()
    pv, cv = prever("vitimas", lote, PRIORIDADE)
    pg, cg = prever("gravidade", lote, PRIORIDADE)
    cols = st.columns(2, gap="medium")
    for i, r in lote.iterrows():
        vit = r.mortos + r.feridos_graves + r.feridos_leves
        real_v = 2 if vit >= 2 else int(vit)
        m_, g_, l_ = r.mortos, r.feridos_graves, r.feridos_leves
        real_g = 4 if (m_ > 0 or g_ >= 2) else 3 if g_ == 1 else 2 if l_ >= 2 else 1 if l_ == 1 else 0
        cv_v, cv_g = pacote["modelos"]["vitimas"]["classes"], pacote["modelos"]["gravidade"]["classes"]
        partes = [f"{m_} morto{'s' if m_ != 1 else ''}" if m_ else None,
                  f"{g_} ferido{'s' if g_ != 1 else ''} grave{'s' if g_ != 1 else ''}" if g_ else None,
                  f"{l_} ferido{'s' if l_ != 1 else ''} leve{'s' if l_ != 1 else ''}" if l_ else None]
        desfecho = ", ".join(p for p in partes if p) or "ninguém ferido"
        with cols[i % 2].container(border=True):
            st.markdown(f"**{r['nome']}**")
            data = pd.to_datetime(r.data).strftime("%d/%m/%Y")
            st.caption(f"BR-{int(r.br)}, km {str(r.km).replace('.', ',')} · {nome_cidade(r.municipio)}/{r.uf} · {data}, "
                       f"{str(r.horario)[:5]} · {r.tipo_acidente} · {r.pessoas} pessoa{'s' if r.pessoas != 1 else ''}, "
                       f"{r.veiculos} veículo{'s' if r.veiculos != 1 else ''} · "
                       f"{r.condicao_metereologica.lower()}, pista {r.tipo_pista.lower()}")
            st.markdown(f"**O que aconteceu:** {desfecho}")
            t = pd.DataFrame({
                "Pergunta": ["Nº de vítimas", "Gravidade"],
                "Real": [cv_v[real_v], cv_g[real_g]],
                "Modelo": [f"{cv_v[cv[i]]} ({fmt_pct(pv[i, cv[i]])})", f"{cv_g[cg[i]]} ({fmt_pct(pg[i, cg[i]])})"],
                "Resultado": ["✅ acertou" if cv[i] == real_v else "❌ errou", "✅ acertou" if cg[i] == real_g else "❌ errou"],
            })
            st.dataframe(t, hide_index=True, width="stretch")
            st.button("Preencher o formulário com este acidente", key=f"ex_{i}", on_click=usar_exemplo, args=(i,))

with aba_sobre:
    n = {k: f"{v:,}".replace(",", ".") for k, v in METRICAS["n"].items()}
    st.markdown(f"""
**O que o modelo faz.** Recebe 11 informações conhecidas na hora da chamada (pessoas, veículos, tipo de acidente, hora,
fase do dia, condição do tempo, tipo de pista, área urbana ou rural e a localização) e estima duas coisas:
o **nº de vítimas** (0, 1 ou 2 ou mais) e a **gravidade** em 5 classes. A causa do acidente ficou de fora de propósito:
ela é definida depois, pela PRF.

**Como foi treinado.** Dados abertos da PRF de 2025, agrupados por ocorrência ({n['total']} acidentes).
Divisão 70/15/15 estratificada, semente 42 — os mesmos acidentes da Entrega 3: treino {n['treino']},
validação {n['validacao']}, teste {n['teste']}. Pré-processamento dentro do pipeline (log e padronização nas
contagens, padronização nas coordenadas, one-hot nas categorias, hora em seno e cosseno) e LightGBM com a
configuração encontrada pelo Optuna. Os pesos do modo "priorizar casos raros" foram escolhidos por validação
cruzada de 3 partições dentro do treino. O teste foi usado uma única vez, para os números abaixo.
""")

    st.subheader("Desempenho no teste")
    linhas = []
    for chave in ["vitimas", "gravidade"]:
        mt = METRICAS[chave]["teste"]
        linhas.append({"Pergunta": pacote["modelos"][chave]["titulo"], "Modelo": "Chute (sempre a classe mais comum)",
                       "Acurácia": fmt_pct(mt["dummy"]["acuracia"], 1), "F1-macro": fmt_num(mt["dummy"]["f1_macro"])})
        for modo, rot in [("equilibrado", "Equilibrado"), ("prioridade", "Priorizar casos raros")]:
            linhas.append({"Pergunta": pacote["modelos"][chave]["titulo"], "Modelo": rot,
                           "Acurácia": fmt_pct(mt[modo]["acuracia"], 1), "F1-macro": fmt_num(mt[modo]["f1_macro"])})
    st.dataframe(pd.DataFrame(linhas), hide_index=True, width="stretch")

    r1, r2 = st.columns(2, gap="large")
    q = r1.radio("Pergunta", ["Nº de vítimas", "Gravidade (5 classes)"], horizontal=True, key="sobre_q")
    md = r2.radio("Modo", ["Equilibrado", "Priorizar casos raros"], horizontal=True, key="sobre_m")
    c1, c2 = st.columns([1, 1], gap="large")
    chave = "vitimas" if q == "Nº de vítimas" else "gravidade"
    modo = "equilibrado" if md == "Equilibrado" else "prioridade"
    mt = METRICAS[chave]["teste"][modo]
    classes = pacote["modelos"][chave]["classes"]
    mat = np.array(mt["matriz"])
    norm = mat / mat.sum(1, keepdims=True)
    dm = pd.DataFrame([{"Real": classes[i], "Previsto": classes[j], "Proporção": norm[i, j], "Casos": int(mat[i, j]),
                        "Texto": fmt_pct(norm[i, j])} for i in range(len(classes)) for j in range(len(classes))])
    with c1:
        st.markdown("**Matriz de confusão** (cada linha soma 100%)")
        base = alt.Chart(dm).encode(x=alt.X("Previsto:N", sort=classes, axis=alt.Axis(labelAngle=-30)),
                                    y=alt.Y("Real:N", sort=classes))
        mapa = base.mark_rect().encode(color=alt.Color("Proporção:Q", scale=alt.Scale(scheme="blues", domain=[0, 1]),
                                                       legend=None),
                                       tooltip=["Real", "Previsto", "Casos", alt.Tooltip("Proporção:Q", format=".1%")])
        txt = base.mark_text(fontSize=13).encode(text="Texto:N", color=alt.condition("datum.Proporção > 0.5",
                                                                                  alt.value("white"), alt.value("black")))
        st.altair_chart((mapa + txt).properties(height=55 * len(classes) + 20), width="stretch")
    with c2:
        st.markdown("**Por classe**")
        st.dataframe(pd.DataFrame({
            "Classe": classes,
            "Recall": [fmt_pct(v) for v in mt["recall"]],
            "Precisão": [fmt_pct(v) for v in mt["precisao"]],
        }), hide_index=True, width="stretch")
        st.caption("Recall: dos acidentes reais da classe, quantos o modelo encontrou. "
                   "Precisão: quando o modelo aponta a classe, quantas vezes acerta.")
        st.markdown(f"**Confiança:** em {fmt_pct(mt['confianca_alta_fracao'])} dos acidentes de teste a maior "
                    f"probabilidade passa de {fmt_pct(LIMIAR_CONFIANCA)}; nesses o modelo acerta "
                    f"{fmt_pct(mt['confianca_alta_acuracia'])}.")

    st.subheader("Limitações")
    st.markdown("""
- **Os dados são o registro final da PRF.** Na hora da chamada o nº de pessoas e o tipo de acidente são estimativas,
  então o desempenho real tende a ser um pouco pior.
- **Acidentes sem vítimas são os mais difíceis** de reconhecer e podem estar sub-representados (parte deles é declarada
  online pelo próprio motorista).
- **"Grave" (1 ferido grave) quase não se separa de "Leve único"** com estas informações; o modo priorizar casos raros
  ajuda, mas não resolve.
- **A localização usa a coordenada típica do município**, a menos que se informe a coordenada exata.
- **Um ano de dados (2025)**, só rodovias federais. É um trabalho acadêmico: não substitui o protocolo de despacho.
""")
    v = pacote["versoes"]
    st.caption(f"Projeto Final 2EE · Projetos com Aprendizado de Máquina 2026.2 · UPE · Fernando de Abreu · "
               f"Python {v['python']}, scikit-learn {v['scikit-learn']}, LightGBM {v['lightgbm']}. "
               f"Fonte: Portal de Dados Abertos da PRF.")
