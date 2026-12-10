.PHONY: install lint test data index eval eval-llm eval-gemini run docker
install:  ; python -m pip install -r requirements.txt
lint:     ; ruff check . && ruff format --check .
test:     ; pytest -q
data:     ; python -m scripts.augment && python -m scripts.mutate
index:    ; python -m scripts.build_index
eval:     ; python -m scripts.run_eval --backend rules --split all --gate
eval-llm: ; python -m scripts.run_eval --backend ollama --split test
eval-gemini: ; python -m scripts.run_eval --backend gemini --split dev
run:      ; uvicorn app.main:app --reload --port 8000
docker:   ; docker build -t claimcheck:local .
