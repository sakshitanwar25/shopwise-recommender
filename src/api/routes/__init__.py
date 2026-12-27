from src.api.routes.health import router as health_router
from src.api.routes.products import router as products_router
from src.api.routes.recommendations import router as recommendations_router
from src.api.routes.users import router as users_router

__all__ = [
    "health_router",
    "products_router",
    "recommendations_router",
    "users_router",
]
