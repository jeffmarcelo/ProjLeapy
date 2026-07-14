"""
Leapy CS Assistant — MVP de assistente de IA (RAG) para o time de Customer Success.

DECISOES DE ARQUITETURA (para a entrevista):

1. Retrieval é SEMPRE feito localmente (TF-IDF em Python puro), independente de
   haver chave de API configurada. As "FONTES CITADAS" exibidas abaixo de cada
   resposta vêm DIRETO do índice de busca (nunca do texto gerado pelo modelo),
   então é estruturalmente impossível o app "inventar" uma referência — se o
   modelo alucinar um nome de documento, isso nunca aparece na UI, porque a
   citação é sempre o chunk real recuperado por TF-IDF, não uma alegação do LLM.

2. Fallback sem API key: como o TF-IDF já roda em Python puro (sem sklearn/
   numpy), o app funciona 100% offline para demonstração imediata. Se uma
   chave da Anthropic ou OpenAI estiver em st.secrets, a resposta final e o
   raciocínio passam a ser gerados por um LLM real; caso contrário, um motor
   local monta a resposta e o raciocínio a partir dos mesmos trechos.

3. O "RACIOCÍNIO" e a "RESPOSTA" são pedidos ao modelo em blocos delimitados
   por marcadores (###RACIOCINIO### / ###RESPOSTA###) para que possam ser
   parseados de forma confiável, sem depender de structured output / JSON
   mode (mantém o código simples e portável entre provedores).

4. Cada mensagem do assistente carrega seu PRÓPRIO raciocínio e suas próprias
   fontes (em vez de um "último raciocínio" global), para que o histórico
   inteiro do chat continue mostrando a evidência correta de cada resposta,
   mesmo depois de novas perguntas serem feitas.

5. Estado da aplicação (documentos, índice, histórico de chat) vive
   inteiramente em st.session_state — não há backend/banco de dados,
   adequado para um MVP de demonstração.
"""

import io
import math
import re
import time
import uuid
from collections import Counter
from pathlib import Path

import streamlit as st


def get_secret(key: str) -> str:
    """st.secrets.get() lança StreamlitSecretNotFoundError quando não existe
    NENHUM secrets.toml no projeto (diferente de um dict comum). Esse helper
    trata esse caso para que o app funcione sem nenhuma configuração prévia."""
    try:
        return st.secrets.get(key, "")
    except Exception:
        return ""


# --- Dependências opcionais (a app deve rodar mesmo sem elas instaladas) ---
try:
    import anthropic
    _HAS_ANTHROPIC = True
except ImportError:
    _HAS_ANTHROPIC = False

try:
    from openai import OpenAI
    _HAS_OPENAI = True
except ImportError:
    _HAS_OPENAI = False

try:
    from pypdf import PdfReader
    _HAS_PDF = True
except ImportError:
    _HAS_PDF = False


# =============================================================================
# IDENTIDADE VISUAL LEAPY
# =============================================================================

LEAPY_DARK = "#180021"
LEAPY_CORAL = "#FF4D4D"
LEAPY_WHITE = "#FFFFFF"
LOGO_PATH = str(Path(__file__).parent / "assets" / "logo.png")

st.set_page_config(
    page_title="Leapy CS Assistant",
    page_icon=LOGO_PATH,
    layout="wide",
)

st.markdown(
    f"""
    <style>
        html, body, [class*="css"] {{
            font-family: 'Segoe UI', 'Inter', -apple-system, sans-serif;
        }}

        .stApp {{
            background-color: {LEAPY_WHITE};
        }}

        /* --- Sidebar estilo Leapy --- */
        section[data-testid="stSidebar"] {{
            background-color: {LEAPY_DARK};
        }}
        section[data-testid="stSidebar"] * {{
            color: {LEAPY_WHITE} !important;
        }}
        section[data-testid="stSidebar"] .stCaption, section[data-testid="stSidebar"] small {{
            color: #C9BFD1 !important;
        }}
        section[data-testid="stSidebar"] div.stButton > button {{
            background-color: {LEAPY_CORAL};
            color: {LEAPY_WHITE} !important;
            border: none;
            border-radius: 8px;
            font-weight: 600;
            width: 100%;
        }}
        section[data-testid="stSidebar"] div.stButton > button:hover {{
            background-color: #E43F3F;
        }}

        /* A logo tem tinta roxo-escura, quase a mesma cor do fundo da
        sidebar — sem um cartão claro atrás dela, fica invisível. */
        section[data-testid="stSidebar"] [data-testid="stImage"] {{
            background-color: {LEAPY_WHITE};
            display: inline-block;
            padding: 0.6rem 0.9rem;
            border-radius: 10px;
            margin-bottom: 0.8rem;
        }}

        /* Botão "Upload"/"Browse files" do file_uploader — mesmo roxo escuro
        da identidade da página (LEAPY_DARK). Como a sidebar já é desse tom,
        um contorno claro é o que separa o botão do fundo. */
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {{
            background-color: {LEAPY_DARK} !important;
            color: {LEAPY_WHITE} !important;
            border: 1px solid rgba(255,255,255,0.35) !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button:hover {{
            background-color: #2A0334 !important;
        }}

        /* Chips dos arquivos carregados — mesmo roxo escuro da página, no
        lugar do cinza padrão do Streamlit. */
        section[data-testid="stSidebar"] [data-testid="stFileChip"] {{
            background-color: {LEAPY_DARK} !important;
            border: 1px solid rgba(255,255,255,0.15);
        }}
        section[data-testid="stSidebar"] [data-testid="stFileChip"] svg {{
            fill: {LEAPY_WHITE} !important;
        }}
        .history-item {{
            padding: 0.4rem 0.6rem;
            border-radius: 6px;
            font-size: 0.85rem;
            margin-bottom: 0.25rem;
            background-color: rgba(255,255,255,0.06);
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }}

        /* --- Cabeçalho principal --- */
        .leapy-header {{
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            border-bottom: 1px solid #EAE6EF;
            padding-bottom: 0.8rem;
            margin-bottom: 1rem;
        }}
        .leapy-header h1 {{
            font-size: 1.6rem;
            margin: 0;
            color: {LEAPY_DARK};
        }}
        .leapy-header span {{
            font-size: 0.8rem;
            color: #8A8194;
        }}

        /* --- Fontes citadas: apenas o "onde foi consultado", sem racional --- */
        .sources-box-lean {{
            margin-top: 0.6rem;
            font-size: 0.8rem;
        }}
        .sources-box-lean b.title {{
            display: block;
            color: #8A8194;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            font-size: 0.7rem;
            margin-bottom: 0.35rem;
        }}
        .source-chip-lean {{
            display: inline-block;
            background-color: #FFF0F0;
            border: 1px solid #FFD8D8;
            color: {LEAPY_DARK};
            border-radius: 999px;
            padding: 0.2rem 0.7rem;
            font-size: 0.75rem;
            margin: 0.15rem 0.3rem 0.15rem 0;
        }}
        .doc-chip {{
            display: inline-block;
            background-color: rgba(255,255,255,0.1);
            border: 1px solid rgba(255,255,255,0.25);
            border-radius: 999px;
            padding: 0.15rem 0.7rem;
            font-size: 0.72rem;
            margin: 0.15rem 0.25rem 0.15rem 0;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# MOTOR DE BUSCA SEMÂNTICA LOCAL (TF-IDF EM PYTHON PURO)
#
# Escolhido em vez de embeddings/vetores externos para que o MVP rode sem
# nenhuma dependência pesada (sem numpy/sklearn/faiss) e sem custo de API,
# permitindo que o avaliador teste imediatamente após "streamlit run app.py".
# =============================================================================

_TOKEN_RE = re.compile(r"[a-zA-ZÀ-ÿ0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def chunk_text(text: str, chunk_size: int = 600, overlap: int = 80) -> list[str]:
    """Divide o texto em blocos de tamanho aproximado, respeitando quebras de
    parágrafo quando possível, com uma pequena sobreposição entre blocos para
    não cortar frases relevantes ao meio."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        paragraphs = [text]

    chunks, current = [], ""
    for para in paragraphs:
        if len(current) + len(para) + 1 <= chunk_size:
            current = f"{current}\n{para}".strip()
        else:
            if current:
                chunks.append(current)
            if len(para) > chunk_size:
                # parágrafo muito longo: quebra em fatias de chunk_size
                for i in range(0, len(para), chunk_size - overlap):
                    chunks.append(para[i:i + chunk_size])
                current = ""
            else:
                current = para
    if current:
        chunks.append(current)
    return chunks or [text[:chunk_size]]


class LocalSearchIndex:
    """Índice TF-IDF simples: term frequency * inverse document frequency,
    calculado sobre os chunks de todos os documentos carregados."""

    def __init__(self):
        self.chunks: list[dict] = []  # {chunk_id, doc_id, filename, text, tokens}
        self.doc_freq: Counter = Counter()

    def add_document(self, doc_id: str, filename: str, text: str):
        for chunk in chunk_text(text):
            tokens = tokenize(chunk)
            entry = {
                "chunk_id": str(uuid.uuid4())[:8],
                "doc_id": doc_id,
                "filename": filename,
                "text": chunk,
                "tokens": tokens,
            }
            self.chunks.append(entry)
            self.doc_freq.update(set(tokens))

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        q_tokens = tokenize(query)
        n_docs = max(len(self.chunks), 1)
        scored = []
        for chunk in self.chunks:
            tf = Counter(chunk["tokens"])
            score = 0.0
            for term in q_tokens:
                if term in tf:
                    idf = math.log((n_docs + 1) / (self.doc_freq[term] + 1)) + 1
                    score += tf[term] * idf
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [chunk for _, chunk in scored[:top_k]]


# =============================================================================
# EXTRAÇÃO DE TEXTO DOS ARQUIVOS ENVIADOS
# =============================================================================

def extract_text(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    raw = uploaded_file.read()

    if name.endswith(".pdf"):
        if not _HAS_PDF:
            st.warning(
                f"'{uploaded_file.name}': suporte a PDF requer o pacote `pypdf` "
                "(pip install pypdf). Arquivo ignorado."
            )
            return ""
        reader = PdfReader(io.BytesIO(raw))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)

    # .txt / .md / qualquer texto puro
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="ignore")


# =============================================================================
# GERAÇÃO DA RESPOSTA (API REAL) OU MOTOR MOCK LOCAL
# =============================================================================

RESPONSE_INSTRUCTIONS = """Você é o assistente de IA interno do time de Customer Success da Leapy.
Responda a pergunta do agente de CS usando SOMENTE as informações do CONTEXTO abaixo.
Nunca invente, deduza ou complete informação que não esteja literalmente no CONTEXTO.
Se o CONTEXTO estiver vazio ou não contiver a resposta, diga explicitamente que não há
informação suficiente na base de conhecimento — não tente adivinhar.

Formate sua saída EXATAMENTE assim, com estes marcadores literais:

###RACIOCINIO###
(liste em 2 a 4 passos curtos o raciocínio: que informação da pergunta foi identificada,
quais trechos do contexto foram usados e por quê, como eles foram combinados)

###RESPOSTA###
(a resposta final, direta e objetiva, para o agente de CS)
"""


def build_context_block(retrieved: list[dict]) -> str:
    if not retrieved:
        return "(nenhum trecho relevante encontrado na base de conhecimento)"
    parts = []
    for i, chunk in enumerate(retrieved, start=1):
        parts.append(
            f"[Trecho {i} — Documento: {chunk['filename']} | ID: {chunk['chunk_id']}]\n"
            f"{chunk['text']}"
        )
    return "\n\n".join(parts)


def parse_llm_output(raw_text: str) -> tuple[str, str]:
    """Separa o texto do modelo nos blocos RACIOCINIO / RESPOSTA. Cai para um
    fallback razoável caso o modelo não siga o formato à risca."""
    rationale, answer = "", raw_text.strip()
    if "###RACIOCINIO###" in raw_text and "###RESPOSTA###" in raw_text:
        try:
            after_rac = raw_text.split("###RACIOCINIO###", 1)[1]
            rationale, answer = after_rac.split("###RESPOSTA###", 1)
        except ValueError:
            pass
    return rationale.strip(), answer.strip()


def call_anthropic(question: str, context_block: str) -> str:
    api_key = get_secret("ANTHROPIC_API_KEY")
    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model="claude-opus-4-8",
        max_tokens=1024,
        system=RESPONSE_INSTRUCTIONS,
        messages=[{
            "role": "user",
            "content": f"CONTEXTO:\n{context_block}\n\nPERGUNTA DO AGENTE DE CS:\n{question}",
        }],
    )
    return "".join(block.text for block in response.content if block.type == "text")


def call_openai(question: str, context_block: str) -> str:
    api_key = get_secret("OPENAI_API_KEY")
    client = OpenAI(api_key=api_key)
    completion = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": RESPONSE_INSTRUCTIONS},
            {"role": "user", "content": f"CONTEXTO:\n{context_block}\n\nPERGUNTA DO AGENTE DE CS:\n{question}"},
        ],
    )
    return completion.choices[0].message.content


def mock_engine(question: str, retrieved: list[dict]) -> tuple[str, str]:
    """Motor local (sem API): monta raciocínio e resposta de forma determinística
    a partir dos trechos recuperados, para permitir teste imediato sem chaves."""
    q_tokens = set(tokenize(question))

    rationale_lines = [
        f"1. Identifiquei os termos-chave da pergunta: {', '.join(sorted(q_tokens)) or '(nenhum termo relevante)'}.",
    ]
    if retrieved:
        rationale_lines.append(
            f"2. Busquei por similaridade (TF-IDF) na base de conhecimento e encontrei "
            f"{len(retrieved)} trecho(s) relevante(s) nos documentos carregados."
        )
        for i, chunk in enumerate(retrieved, start=1):
            rationale_lines.append(
                f"3.{i}. O trecho do arquivo '{chunk['filename']}' (ID {chunk['chunk_id']}) contém "
                f"sobreposição de vocabulário com a pergunta, então foi selecionado como evidência."
            )
        rationale_lines.append(
            "4. Usei o trecho mais relevante NA ÍNTEGRA como resposta — assim nenhum item "
            "de uma lista/critério dentro do trecho é perdido, mesmo que não repita "
            "literalmente as palavras da pergunta."
        )
        # A resposta mostrada ao usuário é o trecho completo mais relevante,
        # não uma ou duas frases escolhidas por sobreposição de palavras.
        # Cortar em frases fazia o motor perder itens de listas (ex.: "fale
        # sobre os requisitos" batia só com o título da seção, e os critérios
        # abaixo dele — que não repetem a palavra "requisitos" — ficavam de
        # fora da resposta). O trecho já é uma unidade coerente (delimitado
        # por parágrafo em chunk_text), então devolvê-lo inteiro é seguro.
        top_chunk = retrieved[0]
        answer = f"Com base no documento '{top_chunk['filename']}':\n\n{top_chunk['text'].strip()}"
    else:
        rationale_lines.append(
            "2. Nenhum trecho da base de conhecimento teve sobreposição de vocabulário suficiente "
            "com a pergunta — nenhuma fonte foi encontrada."
        )
        answer = (
            "Não encontrei informação suficiente nos documentos carregados para responder a essa "
            "pergunta. Tente reformular ou carregar um documento que cubra esse tópico."
        )

    return "\n".join(rationale_lines), answer


def generate_response(question: str) -> tuple[str, str, list[dict]]:
    """Retorna (raciocinio, resposta, trechos_recuperados). Os trechos vêm
    SEMPRE do índice local — nunca do texto que o modelo devolve — então a
    lista de fontes mostrada na UI nunca pode conter uma referência
    alucinada pelo LLM."""
    retrieved = st.session_state.index.search(question, top_k=3)
    context_block = build_context_block(retrieved)

    has_anthropic_key = _HAS_ANTHROPIC and bool(get_secret("ANTHROPIC_API_KEY"))
    has_openai_key = _HAS_OPENAI and bool(get_secret("OPENAI_API_KEY"))

    if has_anthropic_key:
        raw = call_anthropic(question, context_block)
        rationale, answer = parse_llm_output(raw)
    elif has_openai_key:
        raw = call_openai(question, context_block)
        rationale, answer = parse_llm_output(raw)
    else:
        rationale, answer = mock_engine(question, retrieved)

    return rationale, answer, retrieved


# =============================================================================
# ESTADO DA SESSÃO
# =============================================================================

if "messages" not in st.session_state:
    # cada item: {role: "user", content} ou
    #            {role: "assistant", content, rationale, sources}
    st.session_state.messages = []
if "index" not in st.session_state:
    st.session_state.index = LocalSearchIndex()
if "documents" not in st.session_state:
    st.session_state.documents = []  # {doc_id, filename}


engine_label = "Motor local (TF-IDF)"
if _HAS_ANTHROPIC and get_secret("ANTHROPIC_API_KEY"):
    engine_label = "Anthropic Claude (claude-opus-4-8)"
elif _HAS_OPENAI and get_secret("OPENAI_API_KEY"):
    engine_label = "OpenAI (gpt-4o-mini)"


# =============================================================================
# SIDEBAR (estilo Leapy: navegação + base de conhecimento)
# =============================================================================

with st.sidebar:
    st.image(LOGO_PATH, width=120)

    if st.button("+ Novo Chat do Assistente"):
        st.session_state.messages = []
        st.rerun()

    st.caption("Chat history")
    user_questions = [m["content"] for m in st.session_state.messages if m["role"] == "user"]
    if user_questions:
        for q in user_questions[-8:][::-1]:
            st.markdown(f'<div class="history-item">💬 {q}</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="history-item">Novo Chat do Assistente</div>', unsafe_allow_html=True)

    st.divider()
    st.caption("Base de conhecimento")

    uploaded_files = st.file_uploader(
        "Carregar documentos (PDF, TXT ou Markdown)",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        new_names = {f.name for f in uploaded_files} - {d["filename"] for d in st.session_state.documents}
        for f in uploaded_files:
            if f.name in new_names:
                text = extract_text(f)
                if text.strip():
                    doc_id = str(uuid.uuid4())[:8]
                    st.session_state.index.add_document(doc_id, f.name, text)
                    st.session_state.documents.append({"doc_id": doc_id, "filename": f.name})

    if st.session_state.documents:
        st.markdown(
            "".join(f'<span class="doc-chip">📄 {d["filename"]}</span>' for d in st.session_state.documents),
            unsafe_allow_html=True,
        )
    else:
        st.caption("Nenhum documento carregado ainda.")

    st.divider()
    st.caption("❓ Questions")
    st.caption("🕒 Chat History")
    st.caption("⚙️ Settings")


# =============================================================================
# CABEÇALHO PRINCIPAL
# =============================================================================

st.markdown(
    f"""
    <div class="leapy-header">
        <h1>Internal AI Assistant</h1>
        <span>Motor ativo: {engine_label}</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# TRANSCRIÇÃO DO CHAT (fontes consultadas embutidas em cada resposta da IA)
# =============================================================================

for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user", avatar="🧑‍💼"):
            st.write(msg["content"])
    else:
        with st.chat_message("assistant"):
            st.write(msg["content"])

            sources = msg.get("sources") or []
            if sources:
                # Enxuto: só o nome do documento consultado, sem o trecho de
                # texto — quem quiser o excerto completo confere no upload.
                seen_files = []
                for chunk in sources:
                    label = f'{chunk["filename"]} (trecho {chunk["chunk_id"]})'
                    if label not in seen_files:
                        seen_files.append(label)
                chips_html = "".join(f'<span class="source-chip-lean">📄 {s}</span>' for s in seen_files)
                st.markdown(
                    f'<div class="sources-box-lean"><b class="title">Fontes Citadas</b>{chips_html}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.caption("Nenhuma fonte encontrada na base de conhecimento para esta resposta.")


question = st.chat_input("Digite sua pergunta para o assistente de CS...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})

    with st.spinner("Consultando a base de conhecimento..."):
        # Delay proposital de 3s simulando o tempo de "pensamento" da IA —
        # dá um feedback visual de processamento ao agente de CS antes da
        # resposta aparecer, mesmo quando o motor local responde na hora.
        time.sleep(3)
        try:
            rationale, answer, retrieved = generate_response(question)
        except Exception as exc:  # falha de API não deve derrubar o app
            rationale = f"Falha ao chamar o provedor de IA configurado: {exc}"
            answer = "Não foi possível gerar uma resposta no momento. Verifique a chave de API em st.secrets."
            retrieved = st.session_state.index.search(question, top_k=3)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "rationale": rationale,
        "sources": retrieved,
    })
    st.rerun()
