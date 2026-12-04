# RoadScan

```bash
pip install -r requirements.txt
python scripts/download_models.py
```

| Dashboard | Command | Open |
|---|---|---|
| React + API | `uvicorn api.main:app --port 8000` | http://localhost:8000 |
| Streamlit | `streamlit run dashboards/streamlit_app.py` | http://localhost:8501 |
| Gradio | `python dashboards/gradio_app.py` | http://localhost:7860 |

Settings: `config.yaml`. GPU: install the CUDA build of PyTorch first.
