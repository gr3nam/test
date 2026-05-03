# PDF 기반 멀티유저 RAG (Streamlit + Supabase)

Supabase Auth, 멀티 세션, RLS(권장)를 사용하는 PDF RAG 챗봇 예제입니다.

## 실행

```bash
pip install -r requirements.txt
```

저장소 **루트**(`ai4ceo`)에 `.env`를 두거나, Streamlit Cloud에서는 Secrets에 `SUPABASE_URL`, `SUPABASE_ANON_KEY` 등을 설정하세요. 앱은 상위 디렉터리의 `.env`도 읽습니다.

```bash
streamlit run multi-users-ref.py
```

## DB

`multi-user-rag-schema.sql` (및 필요 시 `supabase_multi_user_setup.sql`)을 Supabase SQL Editor에서 실행하세요.

## E2E 스크립트

`_e2e_two_accounts.py`는 테스트 계정을 **환경 변수**로만 받습니다. 저장소에 비밀번호를 커밋하지 마세요.
