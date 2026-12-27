"""Внутрішній capability-токен, недоступний LLM; лише для mock MCP бронювання."""
import hashlib
import hmac
import json
import time

def sign(secret: str, args: dict, expires: int | None = None) -> str:
    expires = expires or int(time.time()) + 60
    payload = json.dumps(args, sort_keys=True, ensure_ascii=False, separators=(",",":"))
    digest = hmac.new(secret.encode(), f"{expires}:{payload}".encode(), hashlib.sha256).hexdigest()
    return f"{expires}.{digest}"

def verify(secret: str, args: dict, token: str) -> bool:
    try:
        expires = int(token.split(".")[0])
        return bool(secret) and int(time.time()) <= expires <= int(time.time()) + 120 and hmac.compare_digest(sign(secret,args,expires),token)
    except (ValueError, AttributeError):
        return False
