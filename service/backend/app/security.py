import base64
import hashlib
import hmac
import json
import secrets
import time
import types
from captcha.image import ImageCaptcha
from fastapi import Request, HTTPException, Depends
from sqlalchemy.orm import Session
from backend.app.db import get_db
from backend.app.models import User

DEFAULT_SETTINGS = {"model": "cat", "horizon": 24, "export_format": "pdf", "risk_res": 0.0009}


def hash_password(p):
    salt = secrets.token_hex(8)
    dig = hashlib.pbkdf2_hmac("sha256", p.encode(), salt.encode(), 100_000).hex()
    return salt + "$" + dig


def verify_password(p, h):
    try:
        salt, dig = h.split("$")
        return hmac.compare_digest(dig, hashlib.pbkdf2_hmac("sha256", p.encode(), salt.encode(), 100_000).hex())
    except ValueError:
        return False


_CAPTCHAS = {}


def new_captcha():
    text = "".join(secrets.choice("23456789ABCDEFGHJKMNPQRSTUVWXYZ") for _ in range(5))
    cid = secrets.token_hex(8)
    _CAPTCHAS[cid] = (text, time.time() + 300)
    img = ImageCaptcha(width=220, height=80).generate(text)
    return {"id": cid, "image": "data:image/png;base64," + base64.b64encode(img.getvalue()).decode()}


def check_captcha(cid, text):
    rec = _CAPTCHAS.pop(cid, None)
    if not rec or rec[1] < time.time() or rec[0].lower() != str(text).strip().lower():
        raise HTTPException(400, "Каптча неверна или устарела")


def current_user(request: Request, db: Session = Depends(get_db)):
    uid = request.session.get("uid")
    if uid:
        u = db.get(User, uid)
        if u:
            u.is_guest = False
            return u
    if request.session.get("guest"):
        return types.SimpleNamespace(id=0, login="guest", full_name="Гость", is_guest=True,
                                     email="", country="Россия", region="Иркутская область",
                                     city="", organization="", purpose="ознакомление",
                                     settings=dict(DEFAULT_SETTINGS))
    raise HTTPException(401, "Требуется вход в систему")


def require_user(u=Depends(current_user)):
    if getattr(u, "is_guest", False):
        raise HTTPException(403, "Доступно только зарегистрированным пользователям")
    return u


def user_settings(u):
    try:
        s = json.loads(u.settings) if getattr(u, "settings", None) else {}
    except Exception:
        s = {}
    if s.get("model") == "gb":
        s["model"] = "cat"
    s.setdefault("model", "cat")
    s.setdefault("horizon", 24)
    s.setdefault("export_format", "pdf")
    s.setdefault("risk_res", 0.0027)
    return s