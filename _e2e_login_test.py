"""E2E: after DB email confirm, sign_in each user and touch sessions table (RLS)."""
import json
import os
import sys

from dotenv import load_dotenv
from postgrest.exceptions import APIError
from supabase import create_client


def _insert_session(c, uid: str, sid: str) -> object:
    row_full = {"id": sid, "title": "E2E_bot_session", "user_id": uid}
    row_min = {"id": sid, "title": "E2E_bot_session"}
    try:
        return c.table("sessions").insert(row_full).execute()
    except APIError as e:
        if "user_id" in str(e).lower() or "PGRST204" in str(e):
            return c.table("sessions").insert(row_min).execute()
        raise


def main() -> int:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    load_dotenv(os.path.join(root, ".env"))
    load_dotenv()

    path = os.path.join(os.path.dirname(__file__), "_e2e_accounts.json")
    if not os.path.isfile(path):
        print("ERR missing _e2e_accounts.json", file=sys.stderr)
        return 1

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    url = os.environ["SUPABASE_URL"]
    anon = os.environ["SUPABASE_ANON_KEY"]

    for acc in data["accounts"]:
        email = acc["email"]
        password = acc["password"]
        c = create_client(url, anon)
        r = c.auth.sign_in_with_password({"email": email, "password": password})
        if not r.session:
            print("FAIL login no session", email)
            return 2
        sid = str(__import__("uuid").uuid4())
        uid = str(r.user.id)
        ins = _insert_session(c, uid, sid)
        if not ins.data:
            print("FAIL sessions insert", email, ins)
            return 3
        c.auth.sign_out()
        print("OK", email, "session_insert", ins.data[0].get("id"))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
