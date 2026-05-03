"""E2E: anon sign_up x2, write _e2e_accounts.json for SQL confirm + login test."""
import json
import os
import sys
import uuid

from dotenv import load_dotenv
from supabase import create_client


def main() -> int:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    load_dotenv(os.path.join(root, ".env"))
    load_dotenv()

    url = os.environ.get("SUPABASE_URL")
    anon = os.environ.get("SUPABASE_ANON_KEY")
    if not url or not anon:
        print("ERR missing SUPABASE_URL or SUPABASE_ANON_KEY", file=sys.stderr)
        return 1

    suffix = uuid.uuid4().hex[:12]
    # Supabase rejects some domains (e.g. example.com); use a syntactically valid address.
    accounts = [
        {"email": f"rag.mu.e2e.1.{suffix}@gmail.com", "password": "E2E_Test_Pass_1!x"},
        {"email": f"rag.mu.e2e.2.{suffix}@gmail.com", "password": "E2E_Test_Pass_2!y"},
    ]

    client = create_client(url, anon)
    results = []
    for a in accounts:
        res = client.auth.sign_up({"email": a["email"], "password": a["password"]})
        results.append(
            {
                "email": a["email"],
                "password": a["password"],
                "user_id": str(res.user.id) if res.user else None,
                "immediate_session": bool(res.session),
            }
        )

    out_path = os.path.join(os.path.dirname(__file__), "_e2e_accounts.json")
    payload = {"suffix": suffix, "accounts": results}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
