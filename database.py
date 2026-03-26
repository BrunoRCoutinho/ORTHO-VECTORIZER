"""
database.py
===========
Módulo de conexão e persistência com PostGIS.
Gerencia jobs e feições vetorizadas.
"""

from __future__ import annotations
import os
import json
import logging
from contextlib import asynccontextmanager
from typing import Optional

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlalchemy import text

logger = logging.getLogger(__name__)

DB_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+asyncpg://postgres:troque_esta_senha@localhost:5433/ortho_vectorizer"
)

engine = create_async_engine(DB_URL, echo=False, pool_pre_ping=True)
AsyncSessionLocal = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

@asynccontextmanager
async def get_db():
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise

async def save_job(job_id: str, status: str, params: dict) -> None:
    async with get_db() as db:
        await db.execute(text("""
            INSERT INTO vectorization_jobs (id, status, params)
            VALUES (:id, :status, :params)
            ON CONFLICT (id) DO UPDATE SET status = :status, updated_at = NOW()
        """), {"id": job_id, "status": status, "params": json.dumps(params)})
    logger.info(f"Job {job_id} salvo no banco — status: {status}")

async def update_job(job_id: str, status: str, stats: Optional[dict] = None, error: Optional[str] = None) -> None:
    async with get_db() as db:
        await db.execute(text("""
            UPDATE vectorization_jobs
            SET status = :status,
                stats = :stats,
                error_msg = :error,
                updated_at = NOW()
            WHERE id = :id
        """), {"id": job_id, "status": status, "stats": json.dumps(stats) if stats else None, "error": error})
    logger.info(f"Job {job_id} atualizado — status: {status}")

async def save_features(job_id: str, features: list[dict]) -> int:
    if not features:
        return 0
    async with get_db() as db:
        for feat in features:
            geom = feat.get("geometry")
            if geom is None:
                continue
            geom_wkt = geom.wkt if hasattr(geom, "wkt") else str(geom)
            await db.execute(text("""
                INSERT INTO features (job_id, classe, class_id, conf_score, revisao, geom)
                VALUES (
                    :job_id, :classe, :class_id, :conf_score, :revisao,
                    ST_GeomFromText(:geom, 31983)
                )
            """), {
                "job_id":     job_id,
                "classe":     feat.get("classe", "desconhecido"),
                "class_id":   feat.get("class_id", 0),
                "conf_score": feat.get("conf_score"),
                "revisao":    feat.get("flag_review", False),
                "geom":       geom_wkt,
            })
    logger.info(f"Job {job_id} — {len(features)} feições salvas no PostGIS")
    return len(features)

async def get_job(job_id: str) -> Optional[dict]:
    async with get_db() as db:
        result = await db.execute(text("""
            SELECT id, status, params, stats, error_msg, created_at, updated_at
            FROM vectorization_jobs WHERE id = :id
        """), {"id": job_id})
        row = result.fetchone()
        if not row:
            return None
        return {
            "job_id":     str(row.id),
            "status":     row.status,
            "params":     row.params,
            "stats":      row.stats,
            "error_msg":  row.error_msg,
            "created_at": str(row.created_at),
            "updated_at": str(row.updated_at),
        }

async def get_features(job_id: str, classe: Optional[str] = None) -> list[dict]:
    async with get_db() as db:
        query = """
            SELECT id, classe, class_id, conf_score, revisao,
                   ST_AsGeoJSON(geom) as geojson
            FROM features
            WHERE job_id = :job_id
        """
        params = {"job_id": job_id}
        if classe:
            query += " AND classe = :classe"
            params["classe"] = classe
        result = await db.execute(text(query), params)
        rows = result.fetchall()
        return [
            {
                "id":         row.id,
                "classe":     row.classe,
                "class_id":   row.class_id,
                "conf_score": row.conf_score,
                "revisao":    row.revisao,
                "geometry":   json.loads(row.geojson) if row.geojson else None,
            }
            for row in rows
        ]

async def test_connection() -> bool:
    try:
        async with get_db() as db:
            await db.execute(text("SELECT PostGIS_Version()"))
        logger.info("Conexão com PostGIS OK")
        return True
    except Exception as e:
        logger.error(f"Erro ao conectar no PostGIS: {e}")
        return False
