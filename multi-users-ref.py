"""
PDF 기반 멀티유저 RAG 챗봇 — Supabase Auth + 멀티세션 + RLS(authenticated JWT).
LLM 키는 사이드바 입력. Supabase URL/키는 os.getenv (Streamlit Secrets 동기화).
DB 스키마: multi-user-rag-schema.sql 실행 필요.
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
import time
import uuid
from typing import Any, Dict, List, Optional

import streamlit as st
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import Field, PrivateAttr
from supabase import Client, create_client

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _sync_streamlit_secrets_to_env() -> None:
    # secrets.toml 이 없으면 `st.secrets` 를 bool 로 평가할 때 StreamlitSecretNotFoundError 가 난다.
    try:
        sec = st.secrets
        for key in ("SUPABASE_URL", "SUPABASE_ANON_KEY", "SUPABASE_SERVICE_ROLE_KEY"):
            if key in sec and not os.environ.get(key):
                os.environ[key] = str(sec[key])
    except Exception:
        return


# set_page_config 전에 secrets 반영 (로컬 .env — 실행 cwd와 무관하게 저장소 루트 우선)
load_dotenv(os.path.join(_REPO_ROOT, ".env"))
load_dotenv()
_sync_streamlit_secrets_to_env()

MODEL_OPTIONS = ["gpt-5.5", "claude-opus-4-7", "gemini-3-pro-preview"]

st.set_page_config(
    page_title="PDF 기반 멀티유저 RAG 챗봇",
    page_icon="📚",
    layout="wide",
)


def remove_separators(text: str) -> str:
    if not text:
        return text
    text = re.sub(r"~~([^~]+)~~", r"\1", text)
    text = re.sub(r"\n\s*-{3,}\s*\n", "\n\n", text)
    text = re.sub(r"\n\s*={3,}\s*\n", "\n\n", text)
    text = re.sub(r"\n\s*_{3,}\s*\n", "\n\n", text)
    text = re.sub(r"^\s*-{3,}\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*={3,}\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*_{3,}\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def sanitize_text(text: str) -> str:
    if text is None:
        return ""
    cleaned = text.replace("\x00", "")
    return re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", "", cleaned)


def get_content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def ensure_api_keys_in_env(openai_key: str, anthropic_key: str, gemini_key: str) -> None:
    if openai_key:
        os.environ["OPENAI_API_KEY"] = openai_key.strip()
    if anthropic_key:
        os.environ["ANTHROPIC_API_KEY"] = anthropic_key.strip()
    if gemini_key:
        os.environ["GOOGLE_API_KEY"] = gemini_key.strip()


def get_supabase_url_and_anon() -> tuple[Optional[str], Optional[str]]:
    url = os.getenv("SUPABASE_URL")
    anon = os.getenv("SUPABASE_ANON_KEY")
    return url, anon


def make_supabase_client() -> Optional[Client]:
    url, anon = get_supabase_url_and_anon()
    if not url or not anon:
        return None
    try:
        return create_client(url, anon)
    except Exception:
        return None


def restore_auth(supabase: Client) -> bool:
    at = st.session_state.get("sb_access_token")
    rt = st.session_state.get("sb_refresh_token")
    if not at or not rt:
        return False
    try:
        supabase.auth.set_session(at, rt)
        u = supabase.auth.get_user()
        if u and u.user:
            st.session_state.user_id = u.user.id
            st.session_state.user_email = u.user.email
        return True
    except Exception:
        st.session_state.sb_access_token = None
        st.session_state.sb_refresh_token = None
        st.session_state.user_id = None
        st.session_state.user_email = None
        return False


def ensure_state() -> None:
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "conversation_memory" not in st.session_state:
        st.session_state.conversation_memory = []
    if "processed_files" not in st.session_state:
        st.session_state.processed_files = []
    if "current_session_id" not in st.session_state:
        st.session_state.current_session_id = str(uuid.uuid4())
    if "selected_model" not in st.session_state:
        st.session_state.selected_model = "gpt-5.5"
    if "retriever" not in st.session_state:
        st.session_state.retriever = None
    if "boot_loaded" not in st.session_state:
        st.session_state.boot_loaded = False
    if "selected_session_ui" not in st.session_state:
        st.session_state.selected_session_ui = "새 세션"
    if "user_id" not in st.session_state:
        st.session_state.user_id = None
    if "user_email" not in st.session_state:
        st.session_state.user_email = None
    if "sb_access_token" not in st.session_state:
        st.session_state.sb_access_token = None
    if "sb_refresh_token" not in st.session_state:
        st.session_state.sb_refresh_token = None


class SessionRetriever(BaseRetriever):
    k: int = Field(default=6)
    _supabase: Client = PrivateAttr()
    _embeddings: OpenAIEmbeddings = PrivateAttr()
    _session_id: str = PrivateAttr()

    def __init__(self, supabase_client: Client, embeddings: OpenAIEmbeddings, session_id: str, k: int = 6):
        super().__init__(k=k)
        self._supabase = supabase_client
        self._embeddings = embeddings
        self._session_id = session_id

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> List[Document]:
        query_embedding = self._embeddings.embed_query(query)
        result = self._supabase.rpc(
            "match_session_documents",
            {
                "query_embedding": query_embedding,
                "query_session_id": self._session_id,
                "match_threshold": 0.65,
                "match_count": self.k,
            },
        ).execute()
        docs: List[Document] = []
        for row in result.data or []:
            docs.append(
                Document(
                    page_content=row.get("content", ""),
                    metadata=row.get("metadata", {}) if isinstance(row.get("metadata"), dict) else {},
                )
            )
        return docs


def _table_has_column(supabase: Client, table: str, column: str) -> bool:
    """PostgREST에 컬럼이 없으면 조회 시 오류 → 구 multi-session DB와 호환."""
    key = f"_schema_{table}_{column}"
    if key not in st.session_state:
        try:
            supabase.table(table).select(column).limit(1).execute()
            st.session_state[key] = True
        except Exception:
            st.session_state[key] = False
    return bool(st.session_state[key])


def get_llm(model_name: str, streaming: bool):
    if model_name == "gpt-5.5":
        return ChatOpenAI(
            model="gpt-5.5",
            temperature=1,
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            streaming=streaming,
        )
    if model_name == "claude-opus-4-7":
        return ChatAnthropic(
            model="claude-opus-4-7",
            temperature=1,
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
            streaming=streaming,
        )
    return ChatGoogleGenerativeAI(
        model="gemini-3-pro-preview",
        temperature=1,
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        streaming=streaming,
    )


def get_sessions(supabase: Client) -> List[Dict[str, Any]]:
    last_error: Optional[Exception] = None
    sel = "id, title, created_at, updated_at"
    if _table_has_column(supabase, "sessions", "user_id"):
        sel += ", user_id"
    uid = st.session_state.get("user_id")
    for attempt in range(2):
        try:
            q = supabase.table("sessions").select(sel).order("updated_at", desc=True)
            if _table_has_column(supabase, "sessions", "user_id") and uid:
                q = q.eq("user_id", str(uid))
            result = q.execute()
            return result.data or []
        except Exception as e:
            last_error = e
            if attempt == 0:
                time.sleep(0.3)
    st.warning(f"Supabase 세션 조회 실패: {last_error}")
    return []


def build_retriever(supabase: Optional[Client], session_id: str):
    if not supabase or not os.getenv("OPENAI_API_KEY"):
        return None
    embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))
    return SessionRetriever(supabase, embeddings, session_id=session_id, k=6)


def generate_session_title() -> str:
    user_msg = next((m["content"] for m in st.session_state.chat_history if m["role"] == "user"), "")
    ai_msg = next((m["content"] for m in st.session_state.chat_history if m["role"] == "assistant"), "")
    if not user_msg or not ai_msg:
        return "New Chat"
    if not os.getenv("OPENAI_API_KEY"):
        return (user_msg[:24] + "...") if len(user_msg) > 24 else user_msg
    prompt = f"""질문/답변을 기반으로 한국어 세션 제목 하나만 생성하세요.
질문: {user_msg[:250]}
답변: {ai_msg[:400]}
조건: 20자 내외, 따옴표 금지, 제목만 출력"""
    try:
        llm = ChatOpenAI(model="gpt-5.5", temperature=0.3, openai_api_key=os.getenv("OPENAI_API_KEY"))
        title = llm.invoke(prompt).content.strip().strip('"').strip("'")
        return title[:30] if title else "New Chat"
    except Exception:
        return (user_msg[:24] + "...") if len(user_msg) > 24 else user_msg


def save_session(supabase: Client, session_id: str, clear_after_save: bool = False) -> bool:
    uid = st.session_state.user_id
    if not uid:
        st.error("로그인이 필요합니다.")
        return False
    try:
        title = generate_session_title()
        payload: Dict[str, Any] = {"id": session_id, "title": title}
        if _table_has_column(supabase, "sessions", "user_id"):
            payload["user_id"] = uid
        supabase.table("sessions").upsert(payload, on_conflict="id").execute()

        supabase.table("messages").delete().eq("session_id", session_id).execute()
        rows = []
        for msg in st.session_state.chat_history:
            role = "ai" if msg["role"] == "assistant" else msg["role"]
            rows.append({"session_id": session_id, "role": role, "content": str(msg["content"])})
        if rows:
            supabase.table("messages").insert(rows).execute()

        if clear_after_save:
            st.session_state.chat_history = []
            st.session_state.conversation_memory = []
            st.session_state.processed_files = []
            st.session_state.retriever = None
        return True
    except Exception as e:
        st.error(f"세션 저장 실패: {e}")
        return False


def update_session_title_only(supabase: Client, session_id: str) -> bool:
    if not st.session_state.user_id:
        return False
    try:
        title = generate_session_title()
        supabase.table("sessions").update({"title": title}).eq("id", session_id).execute()
        st.success("제목을 보정했습니다.")
        return True
    except Exception as e:
        st.warning(f"제목 보정 실패: {e}")
        return False


def load_session(supabase: Client, session_id: str) -> bool:
    try:
        rows = (
            supabase.table("messages")
            .select("role, content, created_at")
            .eq("session_id", session_id)
            .order("created_at")
            .execute()
            .data
            or []
        )
        st.session_state.chat_history = []
        st.session_state.conversation_memory = []
        for row in rows:
            role = "assistant" if row["role"] == "ai" else row["role"]
            content = row["content"]
            st.session_state.chat_history.append({"role": role, "content": content})
            if role == "user":
                st.session_state.conversation_memory.append(f"사용자: {content}")
            if role == "assistant":
                st.session_state.conversation_memory.append(f"AI: {content}")
        st.session_state.current_session_id = session_id
        st.session_state.retriever = build_retriever(supabase, session_id)
        return True
    except Exception as e:
        st.warning(f"세션 로드 실패: {e}")
        return False


def delete_session(supabase: Client, session_id: str) -> bool:
    try:
        supabase.table("sessions").delete().eq("id", session_id).execute()
        return True
    except Exception as e:
        st.warning(f"세션 삭제 실패: {e}")
        return False


def save_chunks_to_supabase(supabase: Client, chunks: List[Document], session_id: str) -> int:
    uid = st.session_state.user_id
    if not uid:
        return 0
    sess_row: Dict[str, Any] = {"id": session_id, "title": "New Chat"}
    if _table_has_column(supabase, "sessions", "user_id"):
        sess_row["user_id"] = uid
    supabase.table("sessions").upsert(sess_row, on_conflict="id").execute()

    embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))
    texts = [sanitize_text(c.page_content) for c in chunks if sanitize_text(c.page_content).strip()]
    metas = [c.metadata or {} for c in chunks if sanitize_text(c.page_content).strip()]
    if not texts:
        return 0
    vectors = embeddings.embed_documents(texts)
    linked_count = 0

    for text, meta, vector in zip(texts, metas, vectors):
        content_hash = get_content_hash(text)
        source_file = str(meta.get("source", "unknown.pdf"))
        if _table_has_column(supabase, "documents", "user_id"):
            existing = (
                supabase.table("documents")
                .select("id")
                .eq("content_hash", content_hash)
                .eq("user_id", uid)
                .limit(1)
                .execute()
                .data
                or []
            )
        else:
            existing = (
                supabase.table("documents").select("id").eq("content_hash", content_hash).limit(1).execute().data or []
            )
        if existing:
            doc_id = existing[0]["id"]
        else:
            ins_doc: Dict[str, Any] = {
                "content_hash": content_hash,
                "content": text,
                "source_file": source_file,
                "metadata": {"source": source_file},
                "embedding": vector,
            }
            if _table_has_column(supabase, "documents", "user_id"):
                ins_doc["user_id"] = uid
            doc_row = supabase.table("documents").insert(ins_doc).execute().data
            doc_id = doc_row[0]["id"]
        supabase.table("session_documents").upsert({"session_id": session_id, "document_id": doc_id}).execute()
        linked_count += 1
    return linked_count


def vectordb_file_list(supabase: Client, session_id: str) -> List[str]:
    rows = (
        supabase.table("session_documents")
        .select("documents(source_file)")
        .eq("session_id", session_id)
        .execute()
        .data
        or []
    )
    files = set()
    for row in rows:
        doc = row.get("documents")
        if isinstance(doc, dict) and doc.get("source_file"):
            files.add(str(doc["source_file"]))
    return sorted(files)


def generate_followups(question: str, answer: str, context_text: str) -> List[str]:
    try:
        llm = get_llm(st.session_state.selected_model, streaming=False)
        prompt = f"""질문/답변 기반 후속 질문 3개를 생성하세요.
원 질문: {question}
답변: {answer[:1000]}
컨텍스트: {context_text[:700]}
조건: 각 줄에 질문 1개, 번호/설명 금지"""
        raw = llm.invoke(prompt).content.strip()
        lines = [line.strip("-• ").strip() for line in raw.splitlines() if line.strip()]
        return lines[:3]
    except Exception:
        return []


def sign_in(supabase: Client, email: str, password: str) -> bool:
    try:
        res = supabase.auth.sign_in_with_password({"email": email.strip(), "password": password})
        if res.session:
            st.session_state.sb_access_token = res.session.access_token
            st.session_state.sb_refresh_token = res.session.refresh_token
            st.session_state.user_id = res.user.id
            st.session_state.user_email = res.user.email
            return True
        st.error("로그인에 실패했습니다.")
        return False
    except Exception as e:
        st.error(f"로그인 오류: {e}")
        return False


def sign_out(supabase: Client) -> None:
    try:
        supabase.auth.sign_out()
    except Exception:
        pass
    st.session_state.sb_access_token = None
    st.session_state.sb_refresh_token = None
    st.session_state.user_id = None
    st.session_state.user_email = None
    st.session_state.boot_loaded = False


# ---- UI 스타일 (multi-session-ref + ref.py 요소) ----
st.markdown(
    """
<style>
h1 { font-size: 1.4rem !important; font-weight: 600 !important; color: #ff69b4 !important; }
h2 { font-size: 1.2rem !important; font-weight: 600 !important; color: #ffd700 !important; }
h3 { font-size: 1.1rem !important; font-weight: 600 !important; color: #1f77b4 !important; }
.stChatMessage { font-size: 0.95rem !important; line-height: 1.5 !important; }
.stChatMessage p { font-size: 0.95rem !important; line-height: 1.5 !important; margin: 0.5rem 0 !important; }
.stChatMessage ul, .stChatMessage ol { font-size: 0.95rem !important; line-height: 1.5 !important; margin: 0.5rem 0 !important; }
.stChatMessage li { font-size: 0.95rem !important; line-height: 1.5 !important; margin: 0.3rem 0 !important; }
.stChatMessage strong, .stChatMessage b { font-size: 0.95rem !important; font-weight: 600 !important; }
.stChatMessage blockquote { font-size: 0.95rem !important; line-height: 1.5 !important;
  margin: 0.5rem 0 !important; padding-left: 1rem !important; border-left: 3px solid #e0e0e0 !important; }
.stChatMessage code { font-size: 0.9rem !important; background-color: #f5f5f5 !important;
  padding: 0.2rem 0.4rem !important; border-radius: 3px !important; }
.stChatMessage * { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important; }
.stButton > button { background-color: #ff69b4 !important; color: white !important; border: none !important;
  border-radius: 5px !important; font-weight: bold !important; }
.stButton > button:hover { background-color: #ff1493 !important; }
.stSidebar .stButton > button { font-size: 0.7rem !important; padding: 0.3rem 0.65rem !important; }
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div style="text-align: center; margin-top: -4rem; margin-bottom: 0.5rem;">
  <h1 style="font-size: 2.5rem; font-weight: bold; margin: 0;">
    <span style="color: #1f77b4;">PDF</span>
    <span style="color: #ffffff; font-size: 0.7em;">기반</span>
    <span style="color: #9b59b6;">멀티유저</span>
    <span style="color: #ffd700;">RAG</span>
    <span style="color: #d62728; font-size: 0.7em;">챗봇</span>
  </h1>
</div>
""",
    unsafe_allow_html=True,
)
st.markdown("PDF 파일을 업로드하고 내용에 관해 질문해보세요! (로그인 후 저장·RAG 사용)")

ensure_state()
supabase = make_supabase_client()
if supabase:
    restore_auth(supabase)

url_ok, anon_ok = get_supabase_url_and_anon()
if not url_ok or not anon_ok:
    st.error("SUPABASE_URL / SUPABASE_ANON_KEY 가 없습니다. Streamlit Secrets 또는 환경 변수를 설정하세요.")
    st.caption("SERVICE_ROLE_KEY는 os.getenv로 읽히도록 두었으나, 이 앱은 RLS 적용을 위해 DB 접속에 ANON + 로그인 JWT를 사용합니다.")

if supabase and st.session_state.user_id and not st.session_state.boot_loaded:
    all_sessions = get_sessions(supabase)
    if all_sessions:
        load_session(supabase, all_sessions[0]["id"])
    st.session_state.boot_loaded = True

with st.sidebar:
    st.markdown('<h2 style="color: #1f77b4;">API 키</h2>', unsafe_allow_html=True)
    openai_key = st.text_input("OpenAI API Key", type="password", placeholder="sk-...", key="k_openai")
    anthropic_key = st.text_input("Anthropic API Key", type="password", placeholder="sk-ant-...", key="k_anthropic")
    gemini_key = st.text_input("Google (Gemini) API Key", type="password", placeholder="AIza...", key="k_gemini")
    ensure_api_keys_in_env(openai_key, anthropic_key, gemini_key)

    st.markdown('<h2 style="color: #1f77b4;">LLM 모델 선택</h2>', unsafe_allow_html=True)
    st.session_state.selected_model = st.selectbox(
        "모델 선택",
        MODEL_OPTIONS,
        index=MODEL_OPTIONS.index(st.session_state.selected_model)
        if st.session_state.selected_model in MODEL_OPTIONS
        else 0,
    )

    st.markdown("---")
    st.markdown('<h2 style="color: #9b59b6;">Supabase 로그인</h2>', unsafe_allow_html=True)
    with st.form("sb_login_form", clear_on_submit=False):
        login_id = st.text_input("Login ID (이메일)", key="sb_login_id")
        login_pw = st.text_input("Password", type="password", key="sb_login_pw")
        do_login = st.form_submit_button("로그인", use_container_width=True)

    if do_login and supabase:
        if login_id and login_pw:
            if sign_in(supabase, login_id, login_pw):
                st.session_state.boot_loaded = False
                st.success("로그인되었습니다.")
                st.rerun()
        else:
            st.warning("이메일과 비밀번호를 입력하세요.")

    if st.button("로그아웃", use_container_width=True) and supabase:
        sign_out(supabase)
        st.session_state.boot_loaded = False
        st.session_state.current_session_id = str(uuid.uuid4())
        st.session_state.chat_history = []
        st.session_state.conversation_memory = []
        st.session_state.retriever = None
        st.session_state.processed_files = []
        st.success("로그아웃 완료")
        st.rerun()

    st.page_link("pages/2_회원가입.py", label="회원가입 페이지로 이동", icon="✉️")

    if st.session_state.user_email:
        st.info(f"현재 사용자: {st.session_state.user_email}")
    else:
        st.warning("로그인 후 세션·문서가 사용자별로 분리됩니다.")

    st.markdown("---")
    st.markdown('<h2 style="color: #1f77b4;">세션 관리</h2>', unsafe_allow_html=True)

    selected_session_id: Optional[str] = None
    if supabase and st.session_state.user_id:
        sessions = get_sessions(supabase)
        label_map: Dict[str, str] = {}
        options = ["새 세션"]
        for s in sessions:
            sid = str(s["id"])
            title = s.get("title") or "New Chat"
            label = f"{title} ({sid[:8]})"
            options.append(label)
            label_map[label] = sid

        selected_ui = st.selectbox("세션 리스트", options=options, key="selected_session_ui")
        if selected_ui != "새 세션":
            selected_session_id = label_map.get(selected_ui)

        if st.button("💾 세션저장", use_container_width=True):
            if save_session(supabase, st.session_state.current_session_id, clear_after_save=True):
                st.success("세션 저장 완료. 화면을 초기화했습니다.")
                st.rerun()

        if st.button("📂 세션로드", use_container_width=True, disabled=selected_session_id is None):
            if selected_session_id and load_session(supabase, selected_session_id):
                st.success("세션 로드 완료")
                st.rerun()

        if st.button("🗑️ 세션삭제", use_container_width=True, disabled=selected_session_id is None):
            if selected_session_id and delete_session(supabase, selected_session_id):
                st.session_state.current_session_id = str(uuid.uuid4())
                st.session_state.chat_history = []
                st.session_state.conversation_memory = []
                st.session_state.retriever = None
                st.session_state.processed_files = []
                st.success("세션 삭제 완료")
                st.rerun()

        if st.button("🔄 화면초기화", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.conversation_memory = []
            st.session_state.retriever = None
            st.session_state.processed_files = []
            st.success("화면만 초기화했습니다.")
            st.rerun()

        if st.button("✏️ 제목보정", use_container_width=True):
            if update_session_title_only(supabase, st.session_state.current_session_id):
                st.rerun()

        if st.button("🗂️ vectordb", use_container_width=True):
            files = vectordb_file_list(supabase, st.session_state.current_session_id)
            if files:
                st.info("현재 vectordb 파일 목록\n\n" + "\n".join(files))
            else:
                st.warning("현재 세션의 vectordb 파일이 없습니다.")
    elif supabase and not st.session_state.user_id:
        st.info("로그인하면 세션 관리가 표시됩니다.")
    else:
        st.error("Supabase 연결 정보가 없습니다.")

    st.markdown("---")
    uploaded_files = st.file_uploader("PDF 파일 업로드", type="pdf", accept_multiple_files=True)
    if uploaded_files and st.button("파일 처리하기", use_container_width=True):
        if not supabase or not st.session_state.user_id:
            st.error("로그인 후 다시 시도하세요.")
        elif not os.getenv("OPENAI_API_KEY"):
            st.error("OpenAI API Key가 필요합니다 (임베딩).")
        else:
            with st.spinner("문서 임베딩/저장 중..."):
                all_docs: List[Document] = []
                with tempfile.TemporaryDirectory() as td:
                    for uf in uploaded_files:
                        fp = os.path.join(td, uf.name)
                        with open(fp, "wb") as f:
                            f.write(uf.getbuffer())
                        docs = PyPDFLoader(fp).load()
                        for d in docs:
                            d.metadata["source"] = uf.name
                        all_docs.extend(docs)
                        if uf.name not in st.session_state.processed_files:
                            st.session_state.processed_files.append(uf.name)

                chunks = RecursiveCharacterTextSplitter(
                    chunk_size=500, chunk_overlap=100, length_function=len
                ).split_documents(all_docs)
                linked = save_chunks_to_supabase(supabase, chunks, st.session_state.current_session_id)
                st.session_state.retriever = build_retriever(supabase, st.session_state.current_session_id)
                save_session(supabase, st.session_state.current_session_id, clear_after_save=False)
                st.success(f"청크 {linked}개를 세션에 연결했습니다.")

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(remove_separators(message["content"]), unsafe_allow_html=False)

if prompt := st.chat_input("질문을 입력하세요"):
    if not st.session_state.user_id:
        st.warning("로그인 후 질문할 수 있습니다.")
    else:
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        if st.session_state.retriever is None:
            txt = "먼저 PDF 파일을 업로드하고 처리해주세요."
            with st.chat_message("assistant"):
                st.markdown(remove_separators(txt))
            st.session_state.chat_history.append({"role": "assistant", "content": txt})
        elif supabase:
            try:
                docs = st.session_state.retriever.invoke(prompt)
                if not docs:
                    answer = "관련 문서를 찾지 못했습니다."
                    with st.chat_message("assistant"):
                        st.markdown(remove_separators(answer))
                else:
                    top_docs = docs[:3]
                    context_text = "\n\n".join([d.page_content for d in top_docs])[:8000]
                    memory = "\n".join(st.session_state.conversation_memory[-50:])
                    system_prompt = f"""질문: {prompt}
문서 컨텍스트:
{context_text}
이전 대화:
{memory}
요청: 문서 기반으로 한국어 존댓말 답변을 작성하고, 마크다운 헤딩(# ## ###)을 사용하세요.
답변 중 구분선(---, ===, ___)과 취소선(~~)은 사용하지 마세요."""
                    llm = get_llm(st.session_state.selected_model, streaming=True)
                    answer = ""
                    with st.chat_message("assistant"):
                        ph = st.empty()
                        for chunk in llm.stream(system_prompt):
                            token = chunk.content if hasattr(chunk, "content") else str(chunk)
                            if token:
                                answer += token
                                ph.markdown(remove_separators(answer) + "▌")
                        followups = generate_followups(prompt, answer, context_text)
                        if followups:
                            answer += "\n\n### 💡 더 알아보기\n\n" + "\n".join(
                                [f"{i+1}. {q}" for i, q in enumerate(followups)]
                            )
                        ph.markdown(remove_separators(answer))

                st.session_state.chat_history.append({"role": "assistant", "content": answer})
                st.session_state.conversation_memory.append(f"사용자: {prompt}")
                st.session_state.conversation_memory.append(f"AI: {answer}")
                st.session_state.conversation_memory = st.session_state.conversation_memory[-100:]
                save_session(supabase, st.session_state.current_session_id, clear_after_save=False)
            except Exception as e:
                error_txt = f"오류가 발생했습니다: {e}"
                with st.chat_message("assistant"):
                    st.markdown(remove_separators(error_txt))
                st.session_state.chat_history.append({"role": "assistant", "content": error_txt})
