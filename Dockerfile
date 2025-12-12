# 1. Base Image
FROM python:3.10-slim

# 2. 환경 변수 설정
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# 3. 작업 디렉토리 설정
WORKDIR /app

# 4. 시스템 패키지 설치
RUN apt-get update && apt-get install -y \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 5. 의존성 설치
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 6. 코드 및 모델 복사
COPY main.py .
COPY saved_models_v1 ./saved_models_v1

# 7. [변경] 포트 노출 (80번)
EXPOSE 80

# 8. [변경] 서버 실행 명령 (80번 포트 사용)
# --port 80 옵션이 중요합니다.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "80"]