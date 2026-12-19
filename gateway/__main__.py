import os
import uvicorn
from .app import create_app
from .config import load

if __name__ == "__main__":
    uvicorn.run(create_app(load(os.environ.get("GATEWAY_CONFIG", "config.yaml"))),
                host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))
