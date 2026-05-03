"""
회원가입 페이지 — Supabase Email 확인 후 메인에서 로그인합니다.
"""

import os

import streamlit as st
from dotenv import load_dotenv
from supabase import create_client

# Streamlit 실행 cwd가 달라도 저장소 루트(ai4ceo)의 .env 를 찾도록 함
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def _sync_secrets_to_env() -> None:
    try:
        sec = st.secrets
        for key in ("SUPABASE_URL", "SUPABASE_ANON_KEY", "SUPABASE_SERVICE_ROLE_KEY"):
            if key in sec and not os.environ.get(key):
                os.environ[key] = str(sec[key])
    except Exception:
        return


load_dotenv(os.path.join(_REPO_ROOT, ".env"))
load_dotenv()
_sync_secrets_to_env()

st.set_page_config(page_title="회원가입", page_icon="✉️", layout="centered")

st.markdown(
    """
<style>
h1 { font-size: 1.5rem !important; font-weight: 600 !important; color: #ff69b4 !important; }
.stButton > button { background-color: #ff69b4 !important; color: white !important; border: none !important;
  border-radius: 5px !important; font-weight: bold !important; }
</style>
""",
    unsafe_allow_html=True,
)

st.title("회원가입")
st.caption("이메일로 확인 링크가 발송됩니다. 확인 후 메인 앱에서 로그인하세요.")

url = os.getenv("SUPABASE_URL")
anon = os.getenv("SUPABASE_ANON_KEY")
if not url or not anon:
    st.error("SUPABASE_URL / SUPABASE_ANON_KEY 가 설정되지 않았습니다. Streamlit Secrets 또는 .env 를 확인하세요.")
    st.stop()

client = create_client(url, anon)

with st.form("signup_form"):
    email = st.text_input("이메일", placeholder="you@example.com")
    password = st.text_input("비밀번호", type="password")
    submitted = st.form_submit_button("가입 요청 보내기", use_container_width=True)

if submitted:
    if not email or not password:
        st.warning("이메일과 비밀번호를 입력하세요.")
    elif len(password) < 6:
        st.warning("비밀번호는 6자 이상이어야 합니다.")
    else:
        try:
            res = client.auth.sign_up({"email": email.strip(), "password": password})
            if res.user:
                st.success(
                    "가입 요청이 접수되었습니다. 메일함에서 확인 링크를 누른 뒤, "
                    "메인 앱으로 돌아가 동일한 이메일/비밀번호로 로그인하세요."
                )
                if res.session:
                    st.info("이메일 확인 없이 세션이 발급된 경우, 바로 메인에서 이용할 수 있습니다.")
            else:
                st.error("가입에 실패했습니다.")
        except Exception as e:
            st.error(f"가입 오류: {e}")

st.markdown("---")
st.page_link("multi-users-ref.py", label="메인 앱으로", icon="🏠")
