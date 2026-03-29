# CQM Frontend — Classical & Quantum Models

Flask + Streamlit dashboard for training, saving, and predicting with classical ML and quantum-inspired models.

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Start Flask backend (Terminal 1)
python app.py

# Start Streamlit frontend (Terminal 2)
streamlit run streamlit_app.py
```

## Features

- **Classical Models**: Random Forest, SVM, Logistic Regression, Linear Regression
- **Quantum Models**: Quantum SVM, Quantum Neural Network, Quantum Random Forest
- **Sample Data**: Auto-generates 1000–3000 synthetic samples for training
- **Model Persistence**: All models saved as `.pkl` files in `models/` directory
- **Comparison Dashboard**: Compare accuracy, F1, training time across models

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/algorithms` | GET | List all algorithms |
| `/train` | POST | Train a model |
| `/predict` | POST | Make predictions |
| `/models` | GET | List saved models |
| `/model-info/<file>` | GET | Model metadata |
| `/delete-model/<file>` | DELETE | Delete a model |

## Production Deployment Guide (Server)

To deploy this application safely and scalably on a live server (like AWS EC2, DigitalOcean, or Ubuntu server), you need a production-grade setup instead of standard `npm run dev` and `python app.py`.

### 1. Backend (Flask) Deployment
*Never use Flask's built-in development server (`python app.py`) in production!*
*   **Install Gunicorn**: A production WSGI HTTP Server.
    ```bash
    pip install gunicorn
    ```
*   **Run via Gunicorn**: This handles concurrent requests scaling to multiple background workers.
    ```bash
    gunicorn -w 4 -b 0.0.0.0:5002 app:app
    ```
    *(Note: `app:app` refers to the `app.py` file, and the `app` Flask object inside it)*
*   **Process Management**: Use `systemd` or Supervisor to keep the gunicorn process running in the background and rebooting automatically if it crashes.

### 2. Frontend (React/Vite) Deployment
*Never run `npm run dev` in production as it is unoptimized.*
*   **Build the Production Bundle**:
    ```bash
    cd frontend
    npm run build
    ```
    This generates a `dist/` directory containing highly optimized HTML, CSS, and minified JS files.
*   **Serve statically**:
    These files are purely static. Do not run a node server for them. Instead, point a high-performance web server directly at the `dist` folder.

### 3. Reverse Proxy (Nginx)
Use an **Nginx** web server to sit in front of both operations. It will securely route traffic from port `80` (HTTP) or `443` (HTTPS).
*   **Frontend Routing block**: Route requests for `/` to serve files straight from your `frontend/dist/` directory.
*   **Backend Routing block**: Route all requests hitting `/api` (or port 5002 calls) directly to your Gunicorn process running on `localhost:5002`.
