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

## 이 폴더에서 GitHub로 푸시

이 디렉터리에 이미 `git init`과 첫 커밋이 되어 있을 수 있습니다. [gr3nam/test](https://github.com/gr3nam/test)가 비어 있다면:

```bash
git remote add origin https://github.com/gr3nam/test.git
# 이미 origin이 있으면: git remote set-url origin https://github.com/gr3nam/test.git
git branch -M main
git push -u origin main
```

HTTPS 푸시 시 GitHub **Personal Access Token**을 비밀번호 자리에 입력하세요. SSH를 쓰는 경우 `git remote set-url origin git@github.com:gr3nam/test.git` 후 푸시합니다.
