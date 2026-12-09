from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Optional

from dotenv import load_dotenv
from sqlalchemy import desc

from database import Conversa, Mensagem, SessionLocal

load_dotenv()

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
MAX_TURNOS_JANELA = int(os.getenv("MAX_TURNOS_JANELA", "5"))
REDIS_WINDOW_TTL = int(os.getenv("REDIS_WINDOW_TTL", "1800"))  # 30 minutos


class ConversationMemory:
    """
    Camada de memória híbrida:
      - Redis: janela deslizante ativa por conversa (últimos N turnos, TTL 30 min).
      - SQLite (WAL): fonte da verdade com histórico completo e fallback automático.
    """

    def __init__(
        self,
        redis_url: str = REDIS_URL,
        max_turnos: int = MAX_TURNOS_JANELA,
        ttl_seconds: int = REDIS_WINDOW_TTL,
        session_factory=SessionLocal,
    ) -> None:
        self.redis_url = (redis_url or "").strip()
        self.max_turnos = max_turnos
        self.ttl_seconds = ttl_seconds
        self._session_factory = session_factory
        self._redis = None
        self._redis_aviso_exibido = False
        self._inicializar_redis()

    def _inicializar_redis(self) -> None:
        if not self.redis_url:
            return
        try:
            import redis

            self._redis = redis.from_url(
                self.redis_url,
                decode_responses=True,
                socket_connect_timeout=1.5,
                socket_timeout=1.5,
            )
            self._redis.ping()
            print(f"[MEMORY] Redis conectado em {self.redis_url}")
        except Exception as e:
            self._redis = None
            if not self._redis_aviso_exibido:
                print(
                    f"[MEMORY] Redis indisponível ({e}); operando com fallback direto no SQLite (WAL)."
                )
                self._redis_aviso_exibido = True

    @staticmethod
    def _window_key(conversa_id: str) -> str:
        return f"sb100:chat:{conversa_id}:window"

    def _ler_janela_sqlite(self, conversa_id: str, max_msgs: int) -> list[dict]:
        with self._session_factory() as db:
            rows = (
                db.query(Mensagem)
                .filter(Mensagem.conversa_id == conversa_id)
                .order_by(desc(Mensagem.id))
                .limit(max_msgs)
                .all()
            )
        rows.reverse()
        return [{"role": r.role, "content": r.content} for r in rows]

    def _aquecer_redis(self, conversa_id: str, mensagens: list[dict], max_msgs: int) -> None:
        if not self._redis or not mensagens:
            return
        key = self._window_key(conversa_id)
        try:
            pipe = self._redis.pipeline()
            pipe.delete(key)
            pipe.rpush(key, *[json.dumps(m, ensure_ascii=False) for m in mensagens])
            pipe.ltrim(key, -max_msgs, -1)
            pipe.expire(key, self.ttl_seconds)
            pipe.execute()
        except Exception as e:
            print(f"[MEMORY] Falha ao aquecer Redis para {conversa_id}: {e}")

    def get_window(self, conversa_id: str, max_turnos: Optional[int] = None) -> list[dict]:
        """
        Retorna os últimos `max_turnos` pares (user/assistant) da conversa.
        Tenta Redis primeiro; em cache miss ou Redis offline, lê do SQLite e repopula o Redis.
        """
        turnos = max_turnos or self.max_turnos
        max_msgs = turnos * 2

        if self._redis:
            key = self._window_key(conversa_id)
            try:
                raw_items = self._redis.lrange(key, -max_msgs, -1)
                if raw_items:
                    self._redis.expire(key, self.ttl_seconds)
                    return [json.loads(item) for item in raw_items]
            except Exception as e:
                print(f"[MEMORY] Erro lendo Redis ({e}); usando fallback SQLite.")

        mensagens = self._ler_janela_sqlite(conversa_id, max_msgs)
        if mensagens:
            self._aquecer_redis(conversa_id, mensagens, max_msgs)
        return mensagens

    def append_turn(
        self,
        conversa_id: str,
        pergunta: str,
        resposta: str,
        metadata: Optional[dict] = None,
    ) -> None:
        """
        Persiste o turno (pergunta + resposta) no SQLite (fonte da verdade)
        e atualiza a janela deslizante no Redis (write-through).
        """
        meta = metadata or {}
        referencias = meta.get("referencias_principais")
        latencias = meta.get("latencias")

        with self._session_factory() as db:
            msg_user = Mensagem(
                conversa_id=conversa_id,
                role="user",
                content=pergunta,
            )
            msg_assistant = Mensagem(
                conversa_id=conversa_id,
                role="assistant",
                content=resposta,
                referencias_json=(
                    json.dumps(referencias, ensure_ascii=False)
                    if referencias is not None
                    else None
                ),
                confidence_score=meta.get("confidence_score"),
                hallucination_flag=meta.get("hallucination_flag"),
                latencias_json=(
                    json.dumps(latencias, ensure_ascii=False)
                    if latencias is not None
                    else None
                ),
            )
            db.add(msg_user)
            db.add(msg_assistant)

            conversa = db.get(Conversa, conversa_id)
            if conversa is not None:
                conversa.atualizada_em = datetime.now(timezone.utc)
            db.commit()

        if self._redis:
            key = self._window_key(conversa_id)
            max_msgs = self.max_turnos * 2
            try:
                pipe = self._redis.pipeline()
                pipe.rpush(
                    key,
                    json.dumps({"role": "user", "content": pergunta}, ensure_ascii=False),
                    json.dumps({"role": "assistant", "content": resposta}, ensure_ascii=False),
                )
                pipe.ltrim(key, -max_msgs, -1)
                pipe.expire(key, self.ttl_seconds)
                pipe.execute()
            except Exception as e:
                print(f"[MEMORY] Erro atualizando Redis ({e}); turno preservado no SQLite.")

    def invalidate(self, conversa_id: str) -> None:
        """Remove a janela ativa da conversa no Redis."""
        if not self._redis:
            return
        try:
            self._redis.delete(self._window_key(conversa_id))
        except Exception as e:
            print(f"[MEMORY] Erro ao invalidar chave Redis ({conversa_id}): {e}")

    def redis_ok(self) -> bool:
        if not self._redis:
            return False
        try:
            return bool(self._redis.ping())
        except Exception:
            return False


memory_store = ConversationMemory()
