from fastapi import FastAPI

app = FastAPI(
    title="Fraud Detection API",
    version="1.0.0"
)

@app.get("/")
def root():
    return {
        "message": "Fraud Detection API Running"
    }

@app.get("/health")
def health():
    return {
        "status": "healthy"
    }