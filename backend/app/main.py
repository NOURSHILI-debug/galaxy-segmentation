from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.app.config import APP_NAME, APP_VERSION, FRONTEND_ORIGINS
from backend.app.routes.health import router as health_router
from backend.app.routes.analysis import router as analysis_router

app = FastAPI(title=APP_NAME, version=APP_VERSION, description="GALAXY LAB - AI-Powered Galaxy Structure Segmentation")
app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(health_router)
app.include_router(analysis_router)

@app.get("/")
def root():
    return {"app": APP_NAME, "version": APP_VERSION, "docs": "/docs"}
