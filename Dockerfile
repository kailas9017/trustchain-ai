FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Generate data and the stream report at build time so the app starts fast.
RUN python -m trustchain.data.simulate && python -m trustchain.simulate_stream \
 && python -m trustchain.evaluate --seeds 5 && python -m trustchain.evaluate --seeds 5 --german
# Render/other hosts pass $PORT; Hugging Face Spaces uses 7860.
ENV PORT=7860
EXPOSE 7860
CMD streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true
