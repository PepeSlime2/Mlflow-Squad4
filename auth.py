from __future__ import annotations

import os
import re
from datetime import datetime, timedelta, timezone
from typing import Optional

import bcrypt
import jwt
from dotenv import load_dotenv
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from database import Usuario, get_db

load_dotenv()

# Valor publico de desenvolvimento: nunca usar em producao.
JWT_SECRET_KEY_PADRAO = "dev-secret-sb100-change-this-key-in-production-32b"
JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", JWT_SECRET_KEY_PADRAO)
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_DAYS = int(os.getenv("JWT_EXPIRE_DAYS", "7"))

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_bearer_scheme = HTTPBearer(auto_error=False)

router = APIRouter(prefix="/auth", tags=["auth"])


# ── SCHEMAS ──────────────────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    nome: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=5, max_length=255)
    senha: str = Field(..., min_length=6, max_length=72)


class LoginRequest(BaseModel):
    email: str
    senha: str


class UsuarioResponse(BaseModel):
    id: str
    nome: str
    email: str
    criado_em: datetime


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    usuario: UsuarioResponse


# ── HELPERS ──────────────────────────────────────────────────────────────

def _normalizar_email(email: str) -> str:
    return email.strip().lower()


def hash_password(senha: str) -> str:
    return bcrypt.hashpw(senha.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(senha: str, senha_hash: str) -> bool:
    try:
        return bcrypt.checkpw(senha.encode("utf-8"), senha_hash.encode("utf-8"))
    except ValueError:
        return False


def create_access_token(usuario: Usuario) -> str:
    agora = datetime.now(timezone.utc)
    payload = {
        "sub": usuario.id,
        "email": usuario.email,
        "nome": usuario.nome,
        "iat": agora,
        "exp": agora + timedelta(days=JWT_EXPIRE_DAYS),
    }
    return jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)


def decode_access_token(token: str) -> dict:
    try:
        return jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token inválido ou expirado.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def _usuario_to_response(u: Usuario) -> UsuarioResponse:
    return UsuarioResponse(
        id=u.id,
        nome=u.nome,
        email=u.email,
        criado_em=u.criado_em,
    )


# ── DEPENDÊNCIAS FASTAPI ─────────────────────────────────────────────────

def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
) -> Usuario:
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Autenticação necessária.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    payload = decode_access_token(credentials.credentials)
    usuario_id = payload.get("sub")
    usuario = db.get(Usuario, usuario_id) if usuario_id else None
    if usuario is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Usuário não encontrado.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return usuario


def get_optional_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
) -> Optional[Usuario]:
    """
    Modo híbrido: sem header Authorization retorna None (acesso anônimo);
    se vier um Bearer token, valida normalmente e retorna 401 se inválido.
    """
    if credentials is None or not credentials.credentials:
        return None
    return get_current_user(credentials=credentials, db=db)


# ── ROTAS /auth ──────────────────────────────────────────────────────────

@router.post("/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
def register(data: RegisterRequest, db: Session = Depends(get_db)):
    nome = data.nome.strip()
    email = _normalizar_email(data.email)

    if len(nome) < 2:
        raise HTTPException(status_code=400, detail="Informe um nome válido.")
    if not _EMAIL_RE.match(email):
        raise HTTPException(status_code=400, detail="Formato de e-mail inválido.")

    existente = db.query(Usuario).filter(Usuario.email == email).first()
    if existente is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Já existe um usuário cadastrado com este e-mail.",
        )

    usuario = Usuario(
        nome=nome,
        email=email,
        senha_hash=hash_password(data.senha),
    )
    db.add(usuario)
    db.commit()
    db.refresh(usuario)

    token = create_access_token(usuario)
    return AuthResponse(access_token=token, usuario=_usuario_to_response(usuario))


@router.post("/login", response_model=AuthResponse)
def login(data: LoginRequest, db: Session = Depends(get_db)):
    email = _normalizar_email(data.email)
    usuario = db.query(Usuario).filter(Usuario.email == email).first()
    if usuario is None or not verify_password(data.senha, usuario.senha_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="E-mail ou senha inválidos.",
        )

    token = create_access_token(usuario)
    return AuthResponse(access_token=token, usuario=_usuario_to_response(usuario))


@router.get("/me", response_model=UsuarioResponse)
def me(usuario: Usuario = Depends(get_current_user)):
    return _usuario_to_response(usuario)
