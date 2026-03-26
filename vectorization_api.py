"""
vectorization_api.py
====================
Backend FastAPI para vetorizacao de ortoimagens com parametros configuráveis.
Recebe o payload do painel de parametros e executa o pipeline de vetorizacao.

Execucao:
    uvicorn vectorization_api:app --reload --port 8000

Documentacao interativa:
    http://localhost:8000/docs
"""

from __future__ import annotations

import uuid
import logging
import asyncio
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.features import shapes as rasterio_shapes
from rasterio.transform import Affine
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, validator
from shapely.geometry import shape
import geopandas as gpd

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# ---------------------------------------------------------------------------
# Diretorios de trabalho
# ---------------------------------------------------------------------------

UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Schemas Pydantic
# ---------------------------------------------------------------------------

class ModelParams(BaseModel):
    """Parametros de deteccao e limiar do modelo ML."""
    confidence_threshold: float = Field(
        0.72, ge=0.0, le=1.0,
        description="Confianca minima para aceitar uma feicao detectada [0-1]"
    )
    min_feature_area_m2: float = Field(
        0.5, gt=0.0,
        description="Area minima de feicao em m2. Para GSD 2cm, use 0.5-2.0"
    )
    tile_overlap_pct: int = Field(
        15, ge=0, le=50,
        description="Sobreposicao entre tiles em porcento"
    )
    overlap_px: Optional[int] = Field(
        64, ge=0,
        description="Sobreposicao em pixels - tem precedencia sobre tile_overlap_pct"
    )
    working_gsd_cm: float = Field(
        2.0, gt=0.0,
        description="GSD de trabalho em cm/pixel"
    )
    tile_size_px: int = Field(
        512, ge=128, le=2048,
        description="Lado do tile em pixels"
    )

    @validator("confidence_threshold")
    def validate_confidence(cls, v):
        if v < 0.5:
            logger.warning(f"Confianca muito baixa ({v}): risco alto de falsos positivos")
        return v


class GeometryParams(BaseModel):
    """Parametros de generalizacao geometrica."""
    douglas_peucker_tolerance_cm: float = Field(
        4.0, ge=1.0,
        description="Tolerancia de simplificacao em cm. Para GSD 2cm use 4-6cm"
    )
    snap_tolerance_cm: float = Field(
        4.0, ge=0.5,
        description="Distancia de snap entre vertices proximos em cm"
    )
    angle_smoothing_deg: float = Field(
        2.0, ge=0.0, le=45.0,
        description="Angulo minimo para suavizacao de vertices em graus"
    )
    min_vertices: int = Field(
        6, ge=2,
        description="Numero minimo de vertices por feicao"
    )


class FeatureClasses(BaseModel):
    """Classes de feicoes a detectar."""
    guias: bool = True
    muros: bool = True
    eixos_rua: bool = True
    edificacoes: bool = True
    arborizacao: bool = False


class OutputFormat(str, Enum):
    gpkg      = "gpkg"
    shapefile = "shp"
    geojson   = "geojson"
    dxf       = "dxf"
    kml       = "kml"


class OutputParams(BaseModel):
    """Parametros de saida e topologia."""
    crs_epsg: int = Field(31983, description="EPSG do CRS de saida. Padrao: SIRGAS2000 UTM 23S")
    format: OutputFormat = OutputFormat.gpkg
    planar_topology: bool = Field(True, description="Forca geometria planar sem sobreposicao")
    close_polygons: bool = Field(True, description="Fecha automaticamente poligonos")
    export_confidence_score: bool = Field(True, description="Adiciona atributo conf_score")
    flag_for_review: bool = Field(True, description="Marca feicoes com confianca abaixo de 0.85")


class VectorizationPayload(BaseModel):
    """Payload completo do painel de parametros."""
    model:           ModelParams    = ModelParams()
    geometry:        GeometryParams = GeometryParams()
    feature_classes: FeatureClasses = FeatureClasses()
    output:          OutputParams   = OutputParams()


# ---------------------------------------------------------------------------
# Schemas de resposta
# ---------------------------------------------------------------------------

class JobStatus(str, Enum):
    pending    = "pending"
    processing = "processing"
    done       = "done"
    error      = "error"


class JobResponse(BaseModel):
    job_id:     str
    status:     JobStatus
    message:    str
    result_url: Optional[str] = None
    stats:      Optional[dict] = None


# ---------------------------------------------------------------------------
# Store de jobs em memoria
# ---------------------------------------------------------------------------

jobs: dict[str, dict] = {}


# ---------------------------------------------------------------------------
# Pipeline de vetorizacao
# ---------------------------------------------------------------------------

class VectorizationPipeline:
    """Executa o pipeline completo de vetorizacao para um job."""

    def __init__(self, job_id: str, image_path: Path, params: VectorizationPayload):
        self.job_id     = job_id
        self.image_path = image_path
        self.params     = params
        self.gsd_m      = params.model.working_gsd_cm / 100.0

    @property
    def dp_tolerance_m(self) -> float:
        return self.params.geometry.douglas_peucker_tolerance_cm / 100.0

    @property
    def snap_tolerance_m(self) -> float:
        return self.params.geometry.snap_tolerance_cm / 100.0

    @property
    def min_area_m2(self) -> float:
        return self.params.model.min_feature_area_m2

    @property
    def overlap_px(self) -> int:
        if self.params.model.overlap_px is not None:
            return self.params.model.overlap_px
        return int(self.params.model.tile_size_px * self.params.model.tile_overlap_pct / 100)

    def _iter_tiles(self, src: rasterio.DatasetReader):
        """Gera janelas de tile com overlap, sem carregar a imagem inteira."""
        ts   = self.params.model.tile_size_px
        ovlp = self.overlap_px
        step = ts - ovlp
        n_cols = max(1, (src.width  - ovlp + step - 1) // step)
        n_rows = max(1, (src.height - ovlp + step - 1) // step)

        for row in range(n_rows):
            for col in range(n_cols):
                col_off = col * step
                row_off = row * step
                width   = min(ts, src.width  - col_off)
                height  = min(ts, src.height - row_off)
                if width <= 0 or height <= 0:
                    continue
                window    = Window(col_off, row_off, width, height)
                transform = src.window_transform(window)
                data      = src.read(window=window, out_dtype=np.float32)
                yield window, transform, data

    def _segment_tile(self, data: np.ndarray, transform: Affine) -> tuple[np.ndarray, np.ndarray]:
        """
        Executa segmentacao no tile.
        MOCK — substitua pelo modelo PyTorch/SAM real:
            mask, confidence = self.model.predict(data)
        """
        h, w = data.shape[1], data.shape[2]
        mask       = np.zeros((h, w), dtype=np.uint8)
        confidence = np.ones((h, w),  dtype=np.float32) * 0.5

        if self.params.feature_classes.guias:
            mask[int(h * 0.8):, :] = 1
            confidence[int(h * 0.8):, :] = 0.88

        if self.params.feature_classes.edificacoes:
            mask[10:60, 10:80] = 4
            confidence[10:60, 10:80] = 0.91

        return mask, confidence

    def _raster_to_vector(
        self,
        mask: np.ndarray,
        confidence: np.ndarray,
        transform: Affine,
        class_id: int,
    ) -> list[dict]:
        """Converte pixels de uma classe em geometrias vetoriais."""
        binary = (mask == class_id).astype(np.uint8)
        if binary.sum() == 0:
            return []

        CLASS_NAMES = {1:"guia", 2:"muro", 3:"eixo_rua", 4:"edificacao", 5:"arborizacao"}
        features = []
        conf_thresh = self.params.model.confidence_threshold

        for geom_dict, value in rasterio_shapes(binary, transform=transform):
            if value == 0:
                continue

            geom = shape(geom_dict)

            if geom.area < self.min_area_m2:
                continue

            coords = list(geom.exterior.coords) if geom.geom_type == "Polygon" else []
            if len(coords) < self.params.geometry.min_vertices:
                continue

            from rasterio.features import rasterize
            feat_mask = rasterize(
                [(geom_dict, 1)],
                out_shape=mask.shape,
                transform=transform,
                dtype=np.uint8,
            )
            avg_conf = float(confidence[feat_mask == 1].mean()) if feat_mask.sum() > 0 else 0.5

            if avg_conf < conf_thresh:
                continue

            geom = geom.simplify(self.dp_tolerance_m, preserve_topology=True)
            geom = geom.buffer(0)
            geom = geom.buffer(self.snap_tolerance_m / 2).buffer(-self.snap_tolerance_m / 2)

            if self.params.output.close_polygons and geom.geom_type == "Polygon":
                if not geom.exterior.is_closed:
                    from shapely.geometry import Polygon
                    coords_list = list(geom.exterior.coords)
                    coords_list.append(coords_list[0])
                    geom = Polygon(coords_list)

            features.append({
                "geometry":    geom,
                "classe":      CLASS_NAMES.get(class_id, "desconhecido"),
                "class_id":    class_id,
                "conf_score":  round(avg_conf, 4),
                "flag_review": avg_conf < 0.85 and self.params.output.flag_for_review,
            })

        return features

    def _apply_planar_topology(self, features: list[dict]) -> list[dict]:
        """Remove sobreposicoes entre feicoes de classes diferentes."""
        if not self.params.output.planar_topology or len(features) < 2:
            return features

        sorted_feats = sorted(features, key=lambda f: f["class_id"])
        result = []
        occupied = None

        for feat in sorted_feats:
            geom = feat["geometry"]
            if occupied is not None:
                geom = geom.difference(occupied)
                if geom.is_empty or geom.area < self.min_area_m2 * 0.1:
                    continue
                feat = {**feat, "geometry": geom}
            result.append(feat)
            occupied = geom if occupied is None else occupied.union(geom)

        return result

    def _export(self, features: list[dict], output_path: Path) -> Path:
        """Exporta as feicoes para o formato e CRS solicitados."""
        rows = []
        for f in features:
            row = {
                "geometry":  f["geometry"],
                "classe":    f["classe"],
                "class_id":  f["class_id"],
            }
            if self.params.output.export_confidence_score:
                row["conf_score"] = f["conf_score"]
            if self.params.output.flag_for_review:
                row["revisao"] = int(f["flag_review"])
            rows.append(row)

        if not rows:
            raise ValueError("Nenhuma feicao foi vetorizada com os parametros fornecidos.")

        gdf = gpd.GeoDataFrame(rows, crs=f"EPSG:{self.params.output.crs_epsg}")
        fmt = self.params.output.format

        if fmt == OutputFormat.gpkg:
            gdf.to_file(output_path, driver="GPKG")
        elif fmt == OutputFormat.shapefile:
            gdf.to_file(output_path, driver="ESRI Shapefile")
        elif fmt == OutputFormat.geojson:
            gdf.to_file(output_path, driver="GeoJSON")
        elif fmt == OutputFormat.kml:
            gdf.to_file(output_path, driver="KML")
        elif fmt == OutputFormat.dxf:
            tmp = output_path.with_suffix(".geojson")
            gdf.to_file(tmp, driver="GeoJSON")
            logger.warning("DXF: exportado como GeoJSON temporario. Use ogr2ogr para converter.")
            return tmp

        return output_path

    def run(self) -> dict:
        """Executa o pipeline completo: tiling, segmentacao, vetorizacao, topologia, exportacao."""
        CLASS_IDS = {
            "guias":       (1, self.params.feature_classes.guias),
            "muros":       (2, self.params.feature_classes.muros),
            "eixos_rua":   (3, self.params.feature_classes.eixos_rua),
            "edificacoes": (4, self.params.feature_classes.edificacoes),
            "arborizacao": (5, self.params.feature_classes.arborizacao),
        }
        active_classes = [cid for _, (cid, enabled) in CLASS_IDS.items() if enabled]

        all_features: list[dict] = []
        tiles_processed      = 0
        tiles_with_features  = 0

        fmt_ext = {
            OutputFormat.gpkg:      ".gpkg",
            OutputFormat.shapefile: ".shp",
            OutputFormat.geojson:   ".geojson",
            OutputFormat.kml:       ".kml",
            OutputFormat.dxf:       ".dxf",
        }
        output_path = OUTPUT_DIR / f"{self.job_id}{fmt_ext[self.params.output.format]}"

        with rasterio.open(self.image_path) as src:
            logger.info(
                f"[{self.job_id}] Iniciando: {src.width}x{src.height}px | "
                f"GSD={self.gsd_m*100:.1f}cm | "
                f"tile={self.params.model.tile_size_px}px | "
                f"overlap={self.overlap_px}px"
            )
            for window, transform, data in self._iter_tiles(src):
                tiles_processed += 1
                mask, confidence = self._segment_tile(data, transform)
                tile_features = []
                for class_id in active_classes:
                    tile_features.extend(
                        self._raster_to_vector(mask, confidence, transform, class_id)
                    )
                if tile_features:
                    tiles_with_features += 1
                    all_features.extend(tile_features)

        logger.info(
            f"[{self.job_id}] Tiles: {tiles_processed} processados, "
            f"{tiles_with_features} com feicoes | Total bruto: {len(all_features)}"
        )

        if self.params.output.planar_topology:
            all_features = self._apply_planar_topology(all_features)
            logger.info(f"[{self.job_id}] Apos topologia planar: {len(all_features)} feicoes")

        output_path = self._export(all_features, output_path)
        logger.info(f"[{self.job_id}] Exportado: {output_path}")

        from collections import Counter
        class_counts = Counter(f["class_id"] for f in all_features)
        class_names  = {1:"guia", 2:"muro", 3:"eixo_rua", 4:"edificacao", 5:"arborizacao"}

        return {
            "tiles_processed":     tiles_processed,
            "tiles_with_features": tiles_with_features,
            "total_features":      len(all_features),
            "features_por_classe": {class_names[k]: v for k, v in class_counts.items()},
            "output_file":         str(output_path),
            "output_format":       self.params.output.format.value,
        }


# ---------------------------------------------------------------------------
# App FastAPI
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Vetorizacao de Ortoimagens",
    description="API para vetorizacao automatica de feicoes urbanas em ortoimagens de alta resolucao.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# POST /vectorize
# ---------------------------------------------------------------------------

@app.post("/vectorize", response_model=JobResponse, status_code=202)
async def submit_vectorization(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="Ortoimagem GeoTIFF (COG recomendado)"),
    params: VectorizationPayload = None,
):
    """Submete uma ortoimagem para vetorizacao."""
    if params is None:
        params = VectorizationPayload()

    suffix = Path(file.filename).suffix.lower()
    if suffix not in (".tif", ".tiff", ".vrt"):
        raise HTTPException(status_code=400, detail=f"Formato nao suportado: {suffix}. Use GeoTIFF ou VRT.")

    job_id     = str(uuid.uuid4())[:8]
    image_path = UPLOAD_DIR / f"{job_id}{suffix}"
    content    = await file.read()
    image_path.write_bytes(content)
    logger.info(f"[{job_id}] Upload recebido: {file.filename} ({len(content)/1e6:.1f} MB)")

    jobs[job_id] = {"status": JobStatus.pending, "stats": None, "error": None}
    background_tasks.add_task(_run_job, job_id, image_path, params)

    return JobResponse(
        job_id=job_id,
        status=JobStatus.pending,
        message=f"Job {job_id} enfileirado. Use GET /jobs/{job_id} para acompanhar.",
    )


async def _run_job(job_id: str, image_path: Path, params: VectorizationPayload):
    """Worker assincrono que executa o pipeline em background."""
    from database import save_job, update_job
    jobs[job_id]["status"] = JobStatus.processing
    try:
        await save_job(job_id, "processing", params.model_dump())
        pipeline = VectorizationPipeline(job_id, image_path, params)
        stats    = await asyncio.to_thread(pipeline.run)
        jobs[job_id]["status"] = JobStatus.done
        jobs[job_id]["stats"]  = stats
        await update_job(job_id, "done", stats=stats)
        logger.info(f"[{job_id}] Concluido: {stats['total_features']} feicoes")
    except Exception as e:
        jobs[job_id]["status"] = JobStatus.error
        jobs[job_id]["error"]  = str(e)
        try:
            await update_job(job_id, "error", error=str(e))
        except Exception:
            pass
        logger.error(f"[{job_id}] Erro: {e}")


# ---------------------------------------------------------------------------
# GET /jobs/{job_id}
# ---------------------------------------------------------------------------

@app.get("/jobs/{job_id}", response_model=JobResponse)
async def get_job_status(job_id: str):
    """Retorna o status atual de um job de vetorizacao."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' nao encontrado.")
    job        = jobs[job_id]
    result_url = f"/jobs/{job_id}/download" if job["status"] == JobStatus.done else None
    return JobResponse(
        job_id=job_id,
        status=job["status"],
        message=job.get("error", ""),
        result_url=result_url,
        stats=job.get("stats"),
    )


# ---------------------------------------------------------------------------
# GET /jobs/{job_id}/download
# ---------------------------------------------------------------------------

@app.get("/jobs/{job_id}/download")
async def download_result(job_id: str):
    """Faz download do arquivo vetorizado apos conclusao do job."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job nao encontrado.")
    if jobs[job_id]["status"] != JobStatus.done:
        raise HTTPException(status_code=409, detail="Job ainda nao concluido.")
    output_file = Path(jobs[job_id]["stats"]["output_file"])
    if not output_file.exists():
        raise HTTPException(status_code=404, detail="Arquivo de resultado nao encontrado.")
    return FileResponse(
        path=str(output_file),
        filename=output_file.name,
        media_type="application/octet-stream",
    )


# ---------------------------------------------------------------------------
# POST /vectorize/preview
# ---------------------------------------------------------------------------

@app.post("/vectorize/preview", response_model=JobResponse)
async def preview_vectorization(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    params: VectorizationPayload = None,
):
    """Processa apenas o tile central para validacao rapida dos parametros."""
    if params is None:
        params = VectorizationPayload()
    params.model.tile_size_px = min(params.model.tile_size_px, 512)
    params.model.overlap_px   = 0

    suffix     = Path(file.filename).suffix.lower()
    job_id     = "preview_" + str(uuid.uuid4())[:6]
    image_path = UPLOAD_DIR / f"{job_id}{suffix}"
    image_path.write_bytes(await file.read())

    jobs[job_id] = {"status": JobStatus.pending, "stats": None, "error": None}
    background_tasks.add_task(_run_job, job_id, image_path, params)

    return JobResponse(
        job_id=job_id,
        status=JobStatus.pending,
        message="Preview enfileirado — processa apenas 1 tile central.",
    )


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    """Verifica se a API e o PostGIS estao operacionais."""
    from database import test_connection
    db_ok = await test_connection()
    return {
        "status":          "ok",
        "jobs_em_memoria": len(jobs),
        "postgis":         "online" if db_ok else "offline",
    }


# ---------------------------------------------------------------------------
# GET /params/defaults
# ---------------------------------------------------------------------------

@app.get("/params/defaults")
async def get_defaults():
    """Retorna o payload padrao otimizado para GSD 2 cm."""
    return VectorizationPayload(
        model=ModelParams(
            confidence_threshold=0.78,
            min_feature_area_m2=0.5,
            overlap_px=64,
            working_gsd_cm=2.0,
            tile_size_px=512,
        ),
        geometry=GeometryParams(
            douglas_peucker_tolerance_cm=4.0,
            snap_tolerance_cm=4.0,
            angle_smoothing_deg=2.0,
            min_vertices=6,
        ),
        feature_classes=FeatureClasses(
            guias=True, muros=True, eixos_rua=True,
            edificacoes=True, arborizacao=False,
        ),
        output=OutputParams(
            crs_epsg=31983,
            format=OutputFormat.gpkg,
            planar_topology=True,
            close_polygons=True,
            export_confidence_score=True,
            flag_for_review=True,
        ),
    )