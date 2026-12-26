"""FastAPI application. ``uvicorn waferguard.api.main:app``."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI

from waferguard.agent.security import ActionExecutor
from waferguard.agent.service import Services, build_services
from waferguard.api.deps import AppState
from waferguard.api.routes import router
from waferguard.config import Settings


def create_app(
    settings: Settings | None = None, factory: Callable[[Settings], Services] = build_services
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        config = settings or Settings()
        services = factory(config)  # model, memmap, indexes; audit chain verified here
        secret = config.approval_secret
        executor = ActionExecutor(secret.get_secret_value()) if secret else None
        app.state.wg = AppState(services, executor)
        yield
        for task in list(app.state.wg.tasks):
            task.cancel()

    app = FastAPI(title="WaferGuard triage API", version="1.0.0", lifespan=lifespan)
    app.include_router(router)
    return app


app = create_app()
