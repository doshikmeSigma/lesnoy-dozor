import json
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy.orm import Session
from backend.app.db import get_db
from backend.app.models import User
from backend.app import security as sec

router = APIRouter(prefix="/auth", tags=["auth"])


class RegisterIn(BaseModel):
    login: str
    password: str
    full_name: str
    email: str
    purpose: str = ""
    country: str = "Россия"
    region: str = "Иркутская область"
    city: str = ""
    organization: str = ""
    captcha_id: str
    captcha_text: str


class LoginIn(BaseModel):
    login: str
    password: str


def _profile(u):
    s = sec.user_settings(u) if hasattr(sec, "user_settings") else (json.loads(u.settings) if getattr(u, "settings", None) else {})
    if s.get("model") == "gb":
        s["model"] = "cat"
    return {"id": u.id, "login": u.login, "full_name": u.full_name, "email": u.email,
            "purpose": u.purpose, "country": u.country, "region": u.region, "city": u.city,
            "organization": u.organization, "is_guest": getattr(u, "is_guest", False),
            "settings": s}


@router.get("/captcha")
def captcha():
    return sec.new_captcha()


@router.post("/register")
def register(body: RegisterIn, request: Request, db: Session = Depends(get_db)):
    sec.check_captcha(body.captcha_id, body.captcha_text)
    if len(body.login) < 3 or len(body.password) < 6:
        raise HTTPException(400, "Логин от 3 символов, пароль от 6 символов")
    if not body.full_name.strip() or "@" not in body.email:
        raise HTTPException(400, "Укажите Ф.И.О. и корректную почту")
    if db.query(User).filter((User.login == body.login) | (User.email == body.email)).first():
        raise HTTPException(400, "Логин или почта уже заняты")
    u = User(login=body.login, email=body.email, password_hash=sec.hash_password(body.password),
             full_name=body.full_name, purpose=body.purpose, country=body.country, region=body.region,
             city=body.city, organization=body.organization)
    db.add(u); db.commit(); db.refresh(u)
    request.session["uid"] = u.id
    request.session.pop("guest", None)
    return _profile(u)


@router.post("/login")
def login(body: LoginIn, request: Request, db: Session = Depends(get_db)):
    u = db.query(User).filter(User.login == body.login).first()
    if not u or not sec.verify_password(body.password, u.password_hash):
        raise HTTPException(401, "Неверный логин или пароль")
    request.session["uid"] = u.id
    request.session.pop("guest", None)
    return _profile(u)


@router.post("/guest")
def guest(request: Request):
    request.session.clear()
    request.session["guest"] = True
    return {"ok": True}


@router.post("/logout")
def logout(request: Request):
    request.session.clear()
    return {"ok": True}


@router.get("/me")
def me(u=Depends(sec.current_user)):
    return _profile(u)


@router.put("/me")
def update_me(body: dict, u=Depends(sec.require_user), db: Session = Depends(get_db)):
    for k in ("full_name", "email", "purpose", "country", "region", "city", "organization"):
        if k in body:
            setattr(u, k, str(body[k])[:250])
    db.commit()
    return _profile(u)


@router.put("/settings")
def update_settings(body: dict, u=Depends(sec.require_user), db: Session = Depends(get_db)):
    s = sec.user_settings(u)
    if body.get("model") not in (None, "cat"):
        raise HTTPException(400, "Доступна одна модель: cat (CatBoost)")
    if body.get("model") == "cat":
        s["model"] = "cat"
    if body.get("horizon") in (24, 48, 72):
        s["horizon"] = body["horizon"]
    if body.get("export_format") in ("pdf", "jpeg", "json", "geotiff"):
        s["export_format"] = body["export_format"]
    if body.get("risk_res") in (0.0009, 0.0027, 0.0045, 0.009):
        s["risk_res"] = body["risk_res"]
    u.settings = json.dumps(s, ensure_ascii=False)
    db.commit()
    return s