# UI end-to-end smoke test

Playwright software test against a **local mock OpenAI-compatible endpoint**.
It does not call a paid API and its predictions are not empirical results.

## Prerequisites

- Backend dependencies and `playwright` installed in `backend/.venv`.
- Frontend dependencies installed.
- A fresh SQLite store.

## Run

```bash
export RESEARCH_DB=/tmp/astraclean_e2e/research.db
rm -f "$RESEARCH_DB"

cd backend
# 1) seed demo corrections and a pending review
.venv/bin/python ../frontend/e2e/seed_store.py

# 2) mock model endpoint
.venv/bin/python ../frontend/e2e/mock_llm_server.py > /tmp/astraclean_mock_llm.log 2>&1 &
MOCK_PID=$!

# 3) backend
RESEARCH_DB=$RESEARCH_DB \
LOCAL_LLM_BASE_URL=http://127.0.0.1:8001/v1 \
LOCAL_SMALL_MODEL=mock-model \
LOCAL_LLM_API_KEY=test \
RESEARCH_EMBEDDINGS=0 \
.venv/bin/uvicorn main:app --host 127.0.0.1 --port 8000 > /tmp/astraclean_backend.log 2>&1 &
BACKEND_PID=$!

# 4) frontend
cd ../frontend
BROWSER=none PORT=3000 npm start > /tmp/astraclean_frontend.log 2>&1 &
FRONTEND_PID=$!

# 5) test
cd ..
backend/.venv/bin/python frontend/e2e/research_ui_test.py

kill $FRONTEND_PID $BACKEND_PID $MOCK_PID
```

The test covers: **Clean** upload/run → accept feedback → **Review** queue →
**Knowledge** cases → candidate discovery/approval → promoted rule in Rules →
review rejection. The simplified app has no Qdrant dependency, so there should
be no unrelated 400 responses.
