.PHONY: demo docs test test-fast lint changelog-check

demo:
	bash scripts/run_demo.sh

docs:
	uv run python scripts/render_demo.py

test:
	uv run pytest -n auto

test-fast:
	uv run pytest -m "not slow" -n auto

lint:
	uv run ruff check . && uv run ruff format --check . && uv run ty check

changelog-check:
	bash scripts/check_changelog_fragment.sh origin/main
