import os

os.environ.setdefault("ENV", "test")
os.environ.setdefault("JWT_SECRET", "test-secret-that-is-long-enough-for-tests-123456")
os.environ.setdefault("MONGODB_URI", "mongodb://localhost:27017")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")
os.environ.setdefault("LLM_PROVIDER", "colab")
os.environ.setdefault("COLAB_BASE_URL", "http://localhost:8100")
os.environ.setdefault("COLAB_TOKEN", "test-token")
os.environ.setdefault("AUTO_VERIFY_EMAIL", "true")
os.environ.setdefault("SMTP_HOST", "log")
