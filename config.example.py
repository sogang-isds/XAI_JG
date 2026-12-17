import os
from urllib.parse import urljoin

# Copy this file to config.py and fill in your own values.
# config.py is listed in .gitignore and must never be committed.

# DEBUG Mode
DEBUG = True

# OpenAI
GPT_MODEL = 'gpt-4o'
OPENAI_API_KEY = ""

# LangSmith
LANGCHAIN_PROJECT = "XAI_Jeongguan - Dev"
LANGSMITH_API_KEY = ""

# Serper (Google search used by codes/graph.py)
SERPER_API_KEY = ""

# RabbitMQ (Celery broker for tasks/xai_llm_law.py)
MQ_HOST = 'localhost'
MQ_USER_ID = 'guest'
MQ_USER_PW = 'guest'
MQ_PORT = 5672

# Application root directory
APP_ROOT = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = 'uploads'

# Web server
SERVER_HOST = 'localhost'
SERVER_PORT = 5005

URL_PREFIX = 'xai_law'

# Externally reachable URL of this service
SERVICE_URL = f'http://{SERVER_HOST}:{SERVER_PORT}/{URL_PREFIX}/'
DEFAULT_CALLBACK_URL = urljoin(SERVICE_URL, "callback_result")

MQ_CELERY_BROKER_URL = f'amqp://{MQ_USER_ID}:{MQ_USER_PW}@{MQ_HOST}:{MQ_PORT}//'
MQ_CELERY_BACKEND_URL = f'rpc://{MQ_USER_ID}:{MQ_USER_PW}@{MQ_HOST}:{MQ_PORT}//'

# Celery queue name
CELERY_TASK_NAME = 'dev-xai_llm_law'

# SSL (optional). The server falls back to plain HTTP when these files do not exist.
SSL_CERT = 'resources/ssl/fullchain.pem'
SSL_KEY = 'resources/ssl/privkey.pem'
