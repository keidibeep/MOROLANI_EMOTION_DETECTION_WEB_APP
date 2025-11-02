Project: MOROLANI_UNSPECIFIED_EMOTION_DETECTION_WEB_APP

Contents:
- app.py (Flask backend)
- model.py (training template)
- emotion_recognizer_model.h5 (place your trained model here)
- templates/index.html
- static/style.css
- app_database.db (SQLite file)
- link_to_my_web_app.txt
- requirements.txt

Quick local test:
1. (Optional) create virtual env and activate it.
2. pip install -r requirements.txt
3. Place your trained Keras model at emotion_recognizer_model.h5 (48x48 grayscale input expected).
4. python app.py
5. Open http://127.0.0.1:5000 in your browser.

Quick PythonAnywhere hosting (copy-paste):
1. Sign up at pythonanywhere.com and create a free account.
2. Upload this project folder to your Files page.
3. In the Web tab, create a new web app (Flask, Manual configuration).
4. Point WSGI file to the project's app.py.
5. Install requirements in a Bash console: pip install -r /home/yourusername/MOROLANI_UNSPECIFIED_EMOTION_DETECTION_WEB_APP/requirements.txt
6. Reload your web app.

Note: If you plan to use webcam capture, most free hosts require HTTPS. PythonAnywhere provides HTTPS on its domains.
