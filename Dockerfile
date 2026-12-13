FROM python:3.10-slim
WORKDIR /app
RUN pip install --no-cache-dir typing-extensions sympy networkx jinja2 fsspec filelock numpy pillow flask gunicorn \
 && pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY app/app.py .
COPY model.pt metrics.json ./
EXPOSE 8000
CMD ["gunicorn", "-b", "0.0.0.0:8000", "-w", "1", "--timeout", "120", "app:app"]