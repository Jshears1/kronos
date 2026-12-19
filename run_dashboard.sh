#!/usr/bin/env bash
# Kronos dashboard launcher. Double-click or run: ./run_dashboard.sh
cd "$(dirname "$0")" || exit 1
if [ ! -d venv ]; then echo "No venv found. Run: python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt"; exit 1; fi
source venv/bin/activate
# make sure streamlit is present (idempotent, fast if already installed)
python -c "import streamlit" 2>/dev/null || pip install -q streamlit
echo "Launching Kronos dashboard at http://localhost:8501 ..."
exec streamlit run app.py
