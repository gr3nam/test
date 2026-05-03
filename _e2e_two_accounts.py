"""두 E2E 계정으로 로그인·세션 insert·목록 조회 검증 (Streamlit 없이 Supabase만).

비밀번호는 저장소에 넣지 않습니다. 환경 변수 또는 .env 에서 읽습니다:
  E2E_BOT1_EMAIL, E2E_BOT1_PASSWORD, E2E_BOT1_MARKER (기본 E2E_MARKER_BOT1)
  E2E_BOT2_EMAIL, E2E_BOT2_PASSWORD, E2E_BOT2_MARKER (기본 E2E_MARKER_BOT2)
"""
from __future__ import annotations

import os
import sys
import uuid

from dotenv import load_dotenv
from supabase import create_client


def _load_accounts() -> list[tuple[str, str, str]]:
    pairs = [
        (
            os.environ.get("E2E_BOT1_EMAIL", "").strip(),
            os.environ.get("E2E_BOT1_PASSWORD", "").strip(),
            os.environ.get("E2E_BOT1_MARKER", "E2E_MARKER_BOT1").strip(),
        ),
        (
            os.environ.get("E2E_BOT2_EMAIL", "").strip(),
            os.environ.get("E2E_BOT2_PASSWORD", "").strip(),
            os.environ.get("E2E_BOT2_MARKER", "E2E_MARKER_BOT2").strip(),
        ),
    ]
    for email, password, _ in pairs:
        if not email or not password:
            print(
                "ERR set E2E_BOT1_EMAIL, E2E_BOT1_PASSWORD, E2E_BOT2_EMAIL, E2E_BOT2_PASSWORD "
                "(and optional *_MARKER) in .env",
                file=sys.stderr,
            )
            raise SystemExit(1)
    return pairs  # type: ignore[return-value]


def _table_has_column(c, table: str, column: str) -> bool:
    try:
        c.table(table).select(column).limit(1).execute()
        return True
    except Exception:
        return False


def _insert_session(c, uid: str, sid: str, title: str):
    row: dict = {"id": sid, "title": title}
    if _table_has_column(c, "sessions", "user_id"):
        row["user_id"] = uid
    return c.table("sessions").insert(row).execute()


def main() -> int:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    load_dotenv(os.path.join(root, ".env"))
    load_dotenv()
    accounts = _load_accounts()

    url = os.environ.get("SUPABASE_URL")
    anon = os.environ.get("SUPABASE_ANON_KEY")
    if not url or not anon:
        print("ERR missing SUPABASE_URL / SUPABASE_ANON_KEY", file=sys.stderr)
        return 1

    inserted: list[str] = []
    for email, password, marker in accounts:
        c = create_client(url, anon)
        r = c.auth.sign_in_with_password({"email": email, "password": password})
        if not r.session:
            print("FAIL login", email)
            return 2
        c.auth.set_session(r.session.access_token, r.session.refresh_token)
        uid = str(r.user.id)
        sid = str(uuid.uuid4())
        ins = _insert_session(c, uid, sid, marker)
        if not ins.data:
            print("FAIL insert session", email, ins)
            return 3
        inserted.append(sid)
        lst = c.table("sessions").select("id,title").order("updated_at", desc=True).limit(80).execute()
        titles = [x.get("title") for x in (lst.data or [])]
        if marker not in titles:
            print("FAIL list missing marker", email, marker)
            return 4
        print("OK", email, "sessions_visible", len(lst.data or []))
        c.auth.sign_out()

    c = create_client(url, anon)
    r = c.auth.sign_in_with_password({"email": accounts[0][0], "password": accounts[0][1]})
    c.auth.set_session(r.session.access_token, r.session.refresh_token)
    lst = c.table("sessions").select("title").order("updated_at", desc=True).limit(120).execute()
    titles = [x.get("title") for x in (lst.data or [])]
    u2 = accounts[1][2]
    print("CHECK_U1_sees_U2_marker", u2 in titles, "(False=user별 분리 이상적, True=구스키마로 전역 목록)")
    c.auth.sign_out()

    print("INSERTED_SESSION_IDS", ",".join(inserted))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
