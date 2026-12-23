"""REST API for the AINF-OmniVoice control panel.

Wraps the master ``app.py`` engine directly: one model instance, the same
``voices/`` and ``outputs/`` folders, the same ``settings.json``. Agents call
this instead of driving the Gradio UI.

Run:  .venv\\Scripts\\python.exe -m api.server   (http://127.0.0.1:8002/docs)
"""
