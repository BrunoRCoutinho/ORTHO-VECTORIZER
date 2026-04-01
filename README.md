Ortho Vectorizer
Webapp para vetorização automática de feições urbanas em ortoimagens de alta resolução (GSD 2 cm). Detecta guias, edificações, muros, eixos de rua e arborização a partir de GeoTIFFs, exportando resultados em GeoPackage, Shapefile, GeoJSON ou DXF georeferenciados.

Visão geral
ortoimagem .tif (GSD 2cm)
        │
        ▼
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  Frontend React  │────▶│  API FastAPI      │────▶│  PostGIS         │
│  localhost:5173  │     │  localhost:8000   │     │  localhost:5433  │
└──────────────────┘     └──────────────────┘     └──────────────────┘
   upload + parâmetros     tiling + ML + vetor       persistência
Stack
CamadaTecnologiaFrontendReact + ViteBackendPython 3.11+ · FastAPI · UvicornGeoespacialRasterio · GDAL · Shapely · GeoPandasML (produção)GeoDeep · ONNX RuntimeML (treinamento)GeoAI · PyTorch · SAMBanco de dadosPostgreSQL 16 + PostGIS 3.4FilaRedis 7ContainersDocker + Docker Compose

Estrutura do projeto
ortho-vectorizer/
├── .vscode/
│   ├── settings.json       # configurações do workspace
│   ├── launch.json         # debug F5
│   └── extensions.json     # extensões recomendadas
├── src/
│   ├── vectorization_api.py    # FastAPI — endpoints HTTP
│   ├── ortho_tiler.py          # pipeline de tiling (leitura por janela)
│   ├── ml_inference.py         # orquestrador ML (GeoDeep / ONNX / Mock)
│   ├── geometry_utils.py       # Douglas-Peucker, snap, topologia
│   ├── database.py             # conexão e persistência PostGIS
│   └── ml_inference.py         # wrapper GeoDeep + ONNX customizado
├── frontend/
│   └── src/
│       ├── App.jsx             # componente principal
│       ├── api.js              # cliente HTTP → FastAPI
│       └── components/
│           ├── UploadPanel.jsx # drag-and-drop de GeoTIFF
│           ├── ParamsPanel.jsx # painel de parâmetros
│           └── JobMonitor.jsx  # monitor de jobs em tempo real
├── tests/
├── notebooks/                  # calibração de parâmetros (Jupyter)
├── samples/                    # ortoimagens de teste
├── models/                     # modelos ONNX customizados
├── docs/
│   └── init_db.sql             # schema PostGIS
├── .env.example
├── docker-compose.yml
└── pyproject.toml

Pré-requisitos

Python 3.11+
Node.js 18+
Docker Desktop
VS Code (recomendado)


Instalação
1. Clonar e entrar na pasta
bashgit clone <url-do-repositorio>
cd ortho-vectorizer
2. Criar virtual environment e instalar dependências
powershell# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pip install geodeep onnxruntime Pillow
bash# Linux / macOS
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pip install geodeep onnxruntime Pillow
3. Configurar variáveis de ambiente
bashcp .env.example .env
# Edite .env com suas credenciais
4. Subir banco de dados e Redis
bashdocker compose up -d
5. Instalar dependências do frontend
bashcd frontend
npm install

Execução
Backend (API)
bashcd src
uvicorn vectorization_api:app --reload --port 8000
Acesse a documentação interativa em: http://localhost:8000/docs
Frontend
bashcd frontend
npm run dev
Acesse o painel em: http://localhost:5173
Debug no VS Code
Pressione F5 → selecione "API — FastAPI dev"

Endpoints da API
MétodoRotaDescriçãoGET/healthStatus da API, PostGIS e backend MLGET/params/defaultsParâmetros padrão para GSD 2cmPOST/vectorizeSubmete job de vetorização completoPOST/vectorize/previewPreview rápido — processa apenas 1 tileGET/jobs/{id}Status do jobGET/jobs/{id}/downloadDownload do resultado vetorizadoGET/ml/statusDetalhes do backend ML ativo
Exemplo de payload
json{
  "model": {
    "confidence_threshold": 0.78,
    "min_feature_area_m2": 0.5,
    "overlap_px": 64,
    "working_gsd_cm": 2.0,
    "tile_size_px": 512
  },
  "geometry": {
    "douglas_peucker_tolerance_cm": 5.0,
    "snap_tolerance_cm": 4.0,
    "angle_smoothing_deg": 2.0,
    "min_vertices": 7
  },
  "feature_classes": {
    "guias": true,
    "edificacoes": true,
    "muros": true,
    "eixos_rua": true,
    "arborizacao": false
  },
  "output": {
    "crs_epsg": 31983,
    "format": "gpkg",
    "planar_topology": true,
    "export_confidence_score": true,
    "flag_for_review": true
  }
}

Parâmetros recomendados para GSD 2 cm
ParâmetroValorMotivotile_size_px512Cobre 10,24 × 10,24 m no terrenooverlap_px641,28 m de sobreposição — costura guias entre tilesdouglas_peucker_tolerance_cm4–6 cm2–3× o GSD — preserva curvas reaissnap_tolerance_cm3–5 cm~2px — evita micro-gaps topológicosmin_feature_area_m20.5Filtra tampões e artefatos de texturamin_vertices6–8Remove ruído de segmentaçãoconfidence_threshold0.75–0.82Alta resolução gera mais falsos positivos

Backend ML
O módulo ml_inference.py usa três backends em ordem de prioridade:
1. Modelo ONNX customizado  →  models/segmentation_model.onnx
         ↓ (se não existir)
2. GeoDeep (modelos prontos) →  edificacoes, eixos_rua
         ↓ (se não instalado)
3. Mock (desenvolvimento)    →  todas as classes simuladas
Modelos disponíveis no GeoDeep (sem treino)
ModeloClasseGSD originalbuildingsedificacoes50 cmroadseixos_rua21 cm

Para guias, muros e arborização é necessário treinar um modelo customizado.

Treinar modelo customizado com GeoAI
bash# Instalar GeoAI (requer GPU — use Google Colab)
pip install geoai-py torch torchvision

# Preparar dataset
python -c "
import geoai
geoai.generate_chips(
    image_dir='samples/',
    label_dir='anotacoes/',
    output_dir='chips/',
    chip_size=512,
)
"

# Treinar
python -c "
import geoai
geoai.train_segmentation(
    data_dir='chips/',
    model='unet',
    epochs=50,
    output='models/segmentation_model.pt',
)
"
Após treinar, exporte para ONNX e coloque em models/segmentation_model.onnx.

Classes de feições
ClasseIDDescriçãoguias1Guias, meios-fios, bordas de calçadamuros2Muros, cercas, divisas de loteeixos_rua3Eixos de pista, faixa centraledificacoes4Projeção de telhado / lajearborizacao5Copa de árvores isoladas

Formatos de saída
FormatoDriverUsoGeoPackage (.gpkg)GPKGQGIS, ArcGIS — recomendadoShapefile (.shp)ESRI ShapefileCompatibilidade máximaGeoJSON (.geojson)GeoJSONWeb, API RESTDXF (.dxf)via ogr2ogrAutoCAD, Civil 3DKML (.kml)KMLGoogle Earth
CRS padrão: SIRGAS 2000 / UTM 23S (EPSG:31983)

Docker Compose
yamlservices:
  postgis:   # PostgreSQL 16 + PostGIS 3.4 — porta 5433
  redis:     # Redis 7 — porta 6379
bash# Subir
docker compose up -d

# Verificar status
docker compose ps

# Parar
docker compose down

Tiling para ortoimagens grandes
A leitura é feita 100% por janelas — nunca carrega a imagem inteira na memória.
GSDTile 512px cobreRAM por tile (RGB)2 cm10,24 × 10,24 m~3 MB5 cm25,6 × 25,6 m~3 MB10 cm51,2 × 51,2 m~3 MB

Desenvolvimento
Rodar testes
bashpytest tests/ -v
Lint e formatação
bashruff check src/
ruff format src/
Testar endpoints com REST Client
Abra requests/api_tests.http no VS Code e clique em Send Request.

Roadmap

 Pipeline de tiling (GSD 2cm)
 API FastAPI com 7 endpoints
 Frontend React com painel de parâmetros
 PostGIS + Redis com Docker
 Integração GeoDeep (modelos ONNX prontos)
 Loop de aprendizado ativo (revisão humana)
 Exportação DXF nativa via GDAL
 Modelo customizado para guias e muros
 Plugin QGIS
 Detecção de mudanças entre datas


Licença
Este projeto usa:

GeoDeep — AGPL-3.0 (verificar compatibilidade para uso comercial)
GeoAI — MIT
Demais dependências — MIT / BSD


Créditos
Desenvolvido para aplicações de topografia, engenharia cartográfica e civil.
Bibliotecas utilizadas: FastAPI · Rasterio · GeoPandas · GeoDeep · GeoAI · PostGIS · React
