from fastapi import FastAPI

from app.api.routes import router
from app.core.config import APP_NAME, VERSION

app = FastAPI(
    title=APP_NAME,
    version=VERSION,
    description="Machine Learning Fraud Detection System"
)

app.include_router(router)