# Triển khai Hybrid Docker lên Hugging Face Spaces (Free) & Render

Tài liệu này hướng dẫn đóng gói và triển khai **Calibrated Consensus Web Studio** theo mô hình **Hybrid (Built-in Ollama + BYOK Cloud LLM)** bằng Docker:

- **Chế độ Built-in Ollama (Zero-setup, miễn phí):** Container tự chạy `ollama serve` bên trong và tải nền sẵn 2 model gọn nhẹ (`qwen2.5:1.5b` + `llama3.2:1b`) sau khi web server đã mở cổng `7860`. Người dùng truy cập có thể dùng ngay không cần API key (~20–60 giây/câu trên gói Free **CPU Basic 2 vCPU / 16 GB RAM**).
- **Chế độ BYOK — Bring Your Own Key (Tức thì 2–5 giây):** Ngay trên giao diện Web Studio, người dùng có thể chọn **OpenRouter**, **Groq**, **Google Gemini**, hoặc **Custom OpenAI-Compatible** và nhập API key cá nhân. API key **chỉ lưu tạm trong `sessionStorage` của trình duyệt**, được gửi kèm qua header `X-LLM-API-Key` trên từng request — **server không lưu đĩa và không ghi log key**. Ngay cả khi model built-in đang tải nền (`ollama_warming_up: true`), BYOK vẫn chạy ngay lập tức.
- **Bảo vệ tài nguyên & Sandbox Hardening:** Chạy bằng user non-root `uid=1000`, giới hạn đồng thời (`MAX_CONCURRENT_REQUESTS=1`, hàng đợi `MAX_QUEUED_REQUESTS=8`), giới hạn tần suất theo IP (`RATE_LIMIT_PER_MINUTE=20`), và sandbox cô lập (`python -I`, làm sạch biến môi trường tránh rò rỉ secret, áp dụng `RLIMIT_CPU` / `RLIMIT_FSIZE` / `RLIMIT_AS` trên Linux, timeout `8s`).

---

## 1. Triển khai lên Hugging Face Spaces (Docker SDK — Free CPU Basic)

### Bước 1: Tạo Space mới
1. Truy cập [huggingface.co/new-space](https://huggingface.co/new-space).
2. Đặt tên Space (ví dụ `calibrated-consensus`), chọn **Space SDK = `Docker` → `Blank`**.
3. Chọn phần cứng **CPU Basic — 2 vCPU · 16 GB RAM (Free)**.

### Bước 2: Thêm YAML frontmatter vào `README.md` của Space
Hugging Face Spaces đọc cấu hình Docker từ khối YAML ở đầu file `README.md` trên nhánh mặc định của Space. Đảm bảo phần đầu `README.md` của Space có đúng frontmatter sau:

```yaml
---
title: Calibrated Consensus
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---
```

> **Lưu ý:** Giữ nguyên nội dung `README.md` bên dưới khối `--- ... ---`. Khóa `sdk: docker` và `app_port: 7860` là bắt buộc để HF Spaces định tuyến traffic vào `uvicorn` chạy tại `0.0.0.0:7860`.

### Bước 3: Push mã nguồn lên Space
```bash
git remote add space https://huggingface.co/spaces/<YOUR_HF_USERNAME>/<YOUR_SPACE_NAME>
git push space main
```

(Hoặc dùng **GitHub Actions** đồng bộ tự động nhánh `main` sang Space repo kèm `HF_TOKEN`.)

### Bước 4: Khởi động & Kiểm tra sức khỏe
1. HF Spaces sẽ build `Dockerfile` (`python:3.12-slim` + `uv` + `ollama`, chạy với `USER 1000`).
2. Khi container chạy, `docker/entrypoint.sh` mở cổng `7860` **ngay lập tức** (`exec uv run --no-sync uvicorn ...`) để không bị lỗi startup timeout, đồng thời khởi động `ollama serve` và tải nền `qwen2.5:1.5b` + `llama3.2:1b`.
3. Mở Space URL hoặc kiểm tra endpoint `GET /api/health`:
   - Khi đang tải model: `"ollama_warming_up": true` — UI hiển thị banner thông báo và cho phép dùng BYOK ngay.
   - Khi tải xong: `"ollama_warming_up": false` — sẵn sàng cho cả Built-in Ollama lẫn BYOK.

---

## 2. Triển khai lên Render (Docker — BYOK-Only Mode)

Gói **Render Free Web Service** giới hạn **512 MB RAM**, không đủ để nạp model Ollama cục bộ trong container, nhưng chạy rất mượt ở chế độ **BYOK-only** (tắt built-in Ollama):

1. Vào [dashboard.render.com](https://dashboard.render.com) → **New + → Web Service** → kết nối GitHub repo.
2. Chọn **Language / Runtime: `Docker`** (Render tự nhận `Dockerfile` ở thư mục gốc).
3. Chọn **Instance Type: `Free`**.
4. Trong mục **Environment Variables**, thêm:
   - `DISABLE_BUILTIN_OLLAMA=1` *(bắt buộc trên gói 512 MB RAM — bỏ qua `ollama serve` và warmup)*
   - `DEFAULT_VERIFICATION_MODE=deep` *(tuỳ chọn, khuyến nghị khi người dùng chạy BYOK cloud model tốc độ cao)*
   - `CALIBRATOR_PATH=data/models/calibrator_v1.json` *(tuỳ chọn, bật Learned Logistic Calibrator)*
5. **Health Check Path:** `/api/health`.
6. Bấm **Create Web Service**. Render tự truyền biến `PORT`, và `docker/entrypoint.sh` tự lắng nghe trên `0.0.0.0:${PORT:-7860}`.

---

## 3. Biến môi trường hỗ trợ (Space Variables / Docker `-e`)

| Biến môi trường | Mặc định trong `Dockerfile` | Ý nghĩa |
| :--- | :--- | :--- |
| `PORT` | `7860` | Cổng HTTP của FastAPI/Uvicorn (`7860` cho HF Spaces). |
| `DISABLE_BUILTIN_OLLAMA` | `0` *(unset)* | Đặt `1` để tắt Ollama tích hợp (chế độ BYOK-only cho Render/Fly RAM thấp). |
| `OLLAMA_HOST` | `127.0.0.1:11434` | Địa chỉ lắng nghe nội bộ của `ollama serve`. |
| `OLLAMA_MODELS` | `/tmp/ollama/models` | Thư mục lưu weight model (ghi được bởi `uid=1000`). |
| `OLLAMA_WARMUP_MODELS` | `qwen2.5:1.5b,llama3.2:1b` | Danh sách model (phân tách bằng dấu phẩy) tải nền khi container khởi động. |
| `LOCAL_MODEL` | `qwen2.5:1.5b` | Model mặc định cho Agent A (Generator) ở provider `ollama`. |
| `CRITIC_MODEL` | `llama3.2:1b` | Model mặc định cho Agent B (Critic) ở provider `ollama`. |
| `DEFAULT_VERIFICATION_MODE` | `standard` | Chế độ kiểm chứng mặc định trên UI (`fast` / `standard` / `deep` / `auto`). |
| `MAX_CONCURRENT_REQUESTS` | `1` | Số request chạy song song tối đa (tránh tranh chấp CPU trên 2 vCPU). |
| `MAX_QUEUED_REQUESTS` | `8` | Độ dài hàng đợi tối đa trước khi trả HTTP `429`. |
| `RATE_LIMIT_PER_MINUTE` | `20` | Giới hạn request/phút trên mỗi IP (`0` để tắt). |
| `SANDBOX_TIMEOUT_SECONDS` | `8` | Thời gian chạy tối đa cho mỗi lần thực thi code trong sandbox Python. |
| `ENABLE_API_DOCS` | `false` | Tắt `/docs`, `/redoc`, `/openapi.json` trên Docker/production (`true` khi phát triển cục bộ). |
| `CALIBRATOR_PATH` | *(trống)* | Đặt `data/models/calibrator_v1.json` để bật hiệu chuẩn Logistic đã huấn luyện. |

### Bảo mật phơi bày Backend khi triển khai công khai (Backend Exposure Hardening)

Khi triển khai công khai trên Docker / Hugging Face Spaces, backend áp dụng sẵn các lớp bảo vệ giảm thiểu rò rỉ thông tin:

- **Tắt tài liệu API mặc định:** `/docs`, `/redoc`, và `/openapi.json` bị vô hiệu hóa (`ENABLE_API_DOCS=false`; mặc định `true` cho môi trường phát triển cục bộ).
- **Ẩn thông tin nội bộ & lỗi thô:** Không trả về URL nội bộ (`ollama_url`), đường dẫn hệ thống tệp (`/api/feedback`), hoặc thông điệp stack/exception thô của Python trong các phản hồi `500`/`503` (chi tiết lỗi chỉ được ghi log phía server kèm mã `error_id`).
- **Giới hạn tần suất theo IP (Per-IP Rate Limiting):** Áp dụng đồng bộ cho `/api/ask`, `/api/ask/stream`, `/api/compare`, và `/api/feedback` theo cấu hình `RATE_LIMIT_PER_MINUTE`.
- **Security Headers:** Tự động gắn `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, và `X-Frame-Options: SAMEORIGIN` (tương thích với iframe nhúng của Hugging Face Spaces).

---

## 4. Kiểm thử Docker cục bộ trước khi Deploy

### Build Docker image
```bash
docker build -t calibrated-consensus:latest .
```

### Chạy chế độ Hybrid đầy đủ (giống Hugging Face Spaces Free)
```bash
docker run --rm -p 7860:7860 calibrated-consensus:latest
```
Mở trình duyệt tại **http://127.0.0.1:7860** hoặc kiểm tra nhanh health endpoint:
```bash
curl -s http://127.0.0.1:7860/api/health
```

### Chạy chế độ BYOK-only (giống Render 512 MB RAM, không tải Ollama)
```bash
docker run --rm -p 7860:7860 -e DISABLE_BUILTIN_OLLAMA=1 calibrated-consensus:latest
```

### (Tuỳ chọn) Gắn volume giữ cache model Ollama giữa các lần restart cục bộ
```bash
docker run --rm -p 7860:7860 \
  -v calibrated_ollama_models:/tmp/ollama/models \
  calibrated-consensus:latest
```
