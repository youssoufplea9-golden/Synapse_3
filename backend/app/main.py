import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app import __version__
from backend.app.api.routes import router
from backend.app.config import Settings, get_settings
from backend.app.models import Base
from backend.app.services.records import sync_records
from backend.app.services.storage import purge_expired
from ml.inference.engine import ModelRegistry

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("synapse")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings.storage_dir.mkdir(parents=True, exist_ok=True)
        if settings.database_url.startswith("sqlite:///"):
            from pathlib import Path
            Path(settings.database_url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        kw = {"connect_args": {"check_same_thread": False}} if settings.database_url.startswith("sqlite") else {"pool_pre_ping": True}
        engine = create_engine(settings.database_url, **kw)
        Base.metadata.create_all(engine)
        app.state.settings, app.state.engine = settings, engine
        app.state.sessionmaker = sessionmaker(engine, expire_on_commit=False)
        registry = ModelRegistry(settings.models_dir, settings.device)
        await run_in_threadpool(registry.load)
        app.state.registry = registry
        for task, err in registry.errors.items():
            log.warning("%s model unavailable: %s", task, err)
        with app.state.sessionmaker() as db:
            sync_records(db, registry, settings.reports_dir)
            purge_expired(db, settings.storage_dir)

        async def purge_loop():
            while True:
                await asyncio.sleep(3600)
                try:
                    with app.state.sessionmaker() as db:
                        n = purge_expired(db, settings.storage_dir)
                    if n:
                        log.info("Retention: deleted %d expired analyses", n)
                except Exception:
                    log.exception("Retention purge failed")

        task = asyncio.create_task(purge_loop())
        yield
        task.cancel()
        engine.dispose()

    app = FastAPI(title="SYNAPSE 2.0 API", version=__version__, lifespan=lifespan,
                  description="Brain MRI analysis (classification + tumour segmentation). Academic research prototype; "
                              "not clinically validated.")
    app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
                       allow_methods=["*"], allow_headers=["*"])
    app.include_router(router)

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        log.exception("Unhandled error on %s", request.url.path)
        return JSONResponse(status_code=500, content={"detail": {"code": "internal_error", "message": "Unexpected server error."}})

    return app


app = create_app()
