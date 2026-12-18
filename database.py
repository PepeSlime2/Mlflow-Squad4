from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator

from dotenv import load_dotenv
from sqlalchemy import (
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    create_engine,
    event,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker

load_dotenv()

DEFAULT_POSTGRES_URL = "postgresql+psycopg2://sb100:sb100_pass@localhost:5433/sb100"


def _resolver_database_url() -> str:
    url = (os.getenv("DATABASE_URL") or "").strip()
    if url:
        # Compatibilidade com URLs no formato "postgres://..."
        if url.startswith("postgres://"):
            url = url.replace("postgres://", "postgresql+psycopg2://", 1)
        elif url.startswith("postgresql://"):
            url = url.replace("postgresql://", "postgresql+psycopg2://", 1)
        return url

    # Fallback para SQLite apenas se CHAT_DB_PATH for explicitamente definido (ex.: testes)
    sqlite_path = (os.getenv("CHAT_DB_PATH") or "").strip()
    if sqlite_path:
        if sqlite_path == ":memory:":
            return "sqlite:///:memory:"
        path = Path(sqlite_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{path.as_posix()}"

    return DEFAULT_POSTGRES_URL


DATABASE_URL = _resolver_database_url()
_IS_SQLITE = DATABASE_URL.startswith("sqlite")

if _IS_SQLITE:
    engine = create_engine(
        DATABASE_URL,
        connect_args={"check_same_thread": False},
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _configurar_sqlite_wal(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL;")
        cursor.execute("PRAGMA synchronous=NORMAL;")
        cursor.execute("PRAGMA busy_timeout=5000;")
        cursor.execute("PRAGMA foreign_keys=ON;")
        cursor.close()
else:
    engine = create_engine(
        DATABASE_URL,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
        future=True,
    )


SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)


def _agora_utc() -> datetime:
    return datetime.now(timezone.utc)


def _novo_uuid() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    pass


class Usuario(Base):
    __tablename__ = "usuarios"

    id = Column(String(36), primary_key=True, default=_novo_uuid)
    nome = Column(String(120), nullable=False)
    email = Column(String(255), unique=True, index=True, nullable=False)
    senha_hash = Column(String(255), nullable=False)
    criado_em = Column(DateTime(timezone=True), default=_agora_utc, nullable=False)

    conversas = relationship(
        "Conversa",
        back_populates="usuario",
        cascade="all, delete-orphan",
    )


class Conversa(Base):
    __tablename__ = "conversas"

    id = Column(String(36), primary_key=True, default=_novo_uuid)
    usuario_id = Column(
        String(36),
        ForeignKey("usuarios.id", ondelete="CASCADE"),
        nullable=False,
    )
    titulo = Column(String(200), nullable=False, default="Nova conversa")
    profile = Column(String(64), nullable=False, default="visitante")
    criada_em = Column(DateTime(timezone=True), default=_agora_utc, nullable=False)
    atualizada_em = Column(
        DateTime(timezone=True),
        default=_agora_utc,
        onupdate=_agora_utc,
        nullable=False,
    )

    usuario = relationship("Usuario", back_populates="conversas")
    mensagens = relationship(
        "Mensagem",
        back_populates="conversa",
        cascade="all, delete-orphan",
        order_by="Mensagem.id.asc()",
    )

    __table_args__ = (
        Index("idx_conversas_usuario_atualizada", "usuario_id", "atualizada_em"),
    )


class Mensagem(Base):
    __tablename__ = "mensagens"

    id = Column(Integer, primary_key=True, autoincrement=True)
    conversa_id = Column(
        String(36),
        ForeignKey("conversas.id", ondelete="CASCADE"),
        nullable=False,
    )
    role = Column(String(20), nullable=False)  # "user" | "assistant"
    content = Column(Text, nullable=False)
    referencias_json = Column(Text, nullable=True)
    confidence_score = Column(Float, nullable=True)
    hallucination_flag = Column(Integer, nullable=True)
    latencias_json = Column(Text, nullable=True)
    criada_em = Column(DateTime(timezone=True), default=_agora_utc, nullable=False)

    conversa = relationship("Conversa", back_populates="mensagens")

    __table_args__ = (
        Index("idx_mensagens_conversa_id", "conversa_id", "id"),
    )


class AvaliacaoRun(Base):
    __tablename__ = "avaliacoes_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    experiment_id = Column(String(64), index=True, nullable=False)
    experiment_name = Column(String(255), nullable=False, default="")
    run_id = Column(String(64), unique=True, index=True, nullable=False)
    modelo = Column(String(120), index=True, nullable=False, default="desconhecido")
    status = Column(String(30), nullable=False)
    pontos = Column(Integer, nullable=False)
    observacao = Column(Text, nullable=True)
    avaliado_por = Column(String(120), nullable=True)
    atualizado_em = Column(
        DateTime(timezone=True),
        default=_agora_utc,
        onupdate=_agora_utc,
        nullable=False,
    )

    __table_args__ = (
        Index("idx_avaliacoes_exp_modelo", "experiment_id", "modelo"),
    )


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
    if not _IS_SQLITE:
        with engine.begin() as conn:
            conn.execute(text(
                "ALTER TABLE avaliacoes_runs "
                "ALTER COLUMN status TYPE VARCHAR(30)"
            ))


def db_backend() -> str:
    return "sqlite" if _IS_SQLITE else "postgresql"


def db_ok() -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
