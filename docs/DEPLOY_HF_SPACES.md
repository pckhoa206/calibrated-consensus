# Triển khai Calibrated Consensus lên Hugging Face Spaces (Miễn phí) & Docker / Render

Tài liệu này hướng dẫn 2 cách đưa **Calibrated Consensus** lên môi trường công khai với chi phí **`$0`**:

1. **Hướng 1 (Khuyên dùng, Miễn phí 100% trên Hugging Face Spaces): `SDK = Gradio` + `ZeroGPU (Free)`** dùng [app.py](../app.py) + [requirements.txt](../requirements.txt) — chạy trực tiếp trên gói **ZeroGPU (`zero-a10g`, Free)** với cả **Model Built-in miễn phí (`Qwen/Qwen2.5-Coder-1.5B-Instruct`)** lẫn **BYOK Cloud API** (OpenRouter / Groq / Google Gemini / Custom).
2. **Hướng 2 (Render Free / Self-host / HF Pro): `Docker SDK`** dùng [Dockerfile](../Dockerfile) — giữ nguyên giao diện FastAPI + SSE tại [index.html](../src/verified_ai/web/static/index.html) (*lưu ý: tạo Space `Docker SDK` hoặc `CPU Basic` mới trên Hugging Face hiện yêu cầu gói trả phí; gói Free của Render `512 MB RAM` dùng `DISABLE_BUILTIN_OLLAMA=1` ở chế độ BYOK-only*).

---

## 1. Triển khai Miễn Phí lên Hugging Face Spaces (`SDK = Gradio` + `ZeroGPU`)

### Điểm nổi bật của chế độ Hybrid trên Gradio + ZeroGPU Space
- **Dùng ngay không cần API Key (Built-in ZeroGPU):** Sử dụng `HuggingFaceLocalClient` (`@spaces.GPU(duration=60)`) nạp `Qwen/Qwen2.5-Coder-1.5B-Instruct` trên GPU ZeroGPU miễn phí (cache lưu ở `/tmp/hf_cache` khi có biến `SPACE_ID`).
- **Tăng tốc & Đa dạng model với BYOK (2–5 giây):** Người dùng có thể chuyển Provider sang **OpenRouter**, **Groq**, **Google Gemini**, hoặc **Custom OpenAI-Compatible** và dán API key cá nhân (chỉ dùng trong RAM của phiên hiện tại, không lưu đĩa, không ghi log) để chạy **Deep Debate 2 model khác họ**.
- **An toàn Sandbox & Backend:** Code sinh ra luôn chạy qua `python -I` với biến môi trường đã làm sạch (`sanitized env`, chặn lộ token/secret), giới hạn thời gian `8s` và POSIX `rlimit` (`RLIMIT_CPU`, `RLIMIT_FSIZE`, `RLIMIT_AS` trên Linux).

### Bước 1: Tạo Space miễn phí
1. Truy cập [huggingface.co/new-space](https://huggingface.co/new-space).
2. Đặt tên Space (ví dụ `calibrated-consensus`).
3. Chọn **Space SDK = `Gradio`** (`Blank`), phần cứng **ZeroGPU (Free)**.

### Bước 2: Cấu hình YAML frontmatter ở đầu `README.md` của Space
Khi push lên Hugging Face Space, hãy đặt khối YAML sau ở **đầu file `README.md` trên nhánh `main` của Space** để HF Spaces chạy [app.py](../app.py) trên ZeroGPU:

```yaml
---
title: Calibrated Consensus Studio
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.23.1
app_file: app.py
suggested_hardware: zero-a10g
pinned: false
---
```

> **Lưu ý:** HF Spaces tự cài các thư viện trong [requirements.txt](../requirements.txt) (`transformers`, `accelerate`, `safetensors`, `httpx`, `pydantic`) trên nền CUDA PyTorch có sẵn của ZeroGPU (không ghim cứng `torch` hay `gradio` trong `requirements.txt` để tránh xung đột driver ZeroGPU).

### Bước 3: Cài `hf` CLI, đăng nhập & push lên Space
```bash
# 1. Cài Hugging Face CLI chính thức
curl -LsSf https://hf.co/cli/install.sh | bash
hf --version

# 2. Đăng nhập (mở URL hiển thị trên trình duyệt và nhập mã xác nhận)
hf auth login

# 3. Push repository lên Space
git remote add space https://huggingface.co/spaces/<YOUR_HF_USERNAME>/<YOUR_SPACE_NAME>
git push space main
```

### Biến môi trường tuỳ chọn trên HF Gradio Space (Settings → Variables)
| Biến môi trường | Mặc định | Ý nghĩa |
| :--- | :--- | :--- |
| `CALIBRATOR_PATH` | `data/models/calibrator_v1.json` | Bật/chỉ định file trọng số Logistic Calibrator. |
| `SANDBOX_TIMEOUT_SECONDS` | `8` | Thời gian chạy tối đa cho mỗi lần thực thi code trong sandbox. |
| `HF_HOME` | `/tmp/hf_cache` *(khi có `SPACE_ID`)* | Thư mục lưu cache model Hugging Face có quyền ghi. |

---

## 2. Triển khai bằng Docker (Render Free / Self-host VPS / HF Pro)

Nếu bạn muốn giữ nguyên giao diện **FastAPI + SSE Web Studio** ([index.html](../src/verified_ai/web/static/index.html)) và triển khai lên **Render**, máy chủ VPS riêng, hoặc Hugging Face gói **PRO/Team (`sdk: docker`)**, hãy dùng [Dockerfile](../Dockerfile) + [docker/entrypoint.sh](../docker/entrypoint.sh).

### Chạy trên Render (Free Web Service — BYOK-Only Mode)
Gói **Render Free** giới hạn **512 MB RAM**, không đủ chạy Ollama cục bộ trong container nhưng chạy mượt ở chế độ **BYOK-only**:

1. Vào [dashboard.render.com](https://dashboard.render.com) → **New + → Web Service** → kết nối GitHub repo.
2. Chọn **Language / Runtime: `Docker`**, **Instance Type: `Free`**.
3. Thêm **Environment Variables**:
   - `DISABLE_BUILTIN_OLLAMA=1` *(bắt buộc trên gói 512 MB RAM — bỏ qua `ollama serve` và warmup)*
   - `ENABLE_API_DOCS=false` *(tắt `/docs`, `/redoc`, `/openapi.json`)*
   - `DEFAULT_VERIFICATION_MODE=deep` *(tuỳ chọn, phù hợp khi user dùng BYOK cloud nhanh)*
   - `CALIBRATOR_PATH=data/models/calibrator_v1.json`
4. **Health Check Path:** `/api/health` → **Create Web Service**.

### Biến môi trường hỗ trợ cho bản Docker (`Dockerfile`)
| Biến môi trường | Mặc định trong `Dockerfile` | Ý nghĩa |
| :--- | :--- | :--- |
| `PORT` | `7860` | Cổng HTTP của FastAPI/Uvicorn (`$PORT` trên Render, `7860` cho HF/Docker). |
| `DISABLE_BUILTIN_OLLAMA` | `0` *(unset)* | Đặt `1` để tắt Ollama tích hợp (chế độ BYOK-only cho Render 512 MB RAM). |
| `OLLAMA_HOST` | `127.0.0.1:11434` | Địa chỉ lắng nghe nội bộ của `ollama serve`. |
| `OLLAMA_MODELS` | `/tmp/ollama/models` | Thư mục lưu weight model (ghi được bởi `uid=1000`). |
| `OLLAMA_WARMUP_MODELS` | `qwen2.5:1.5b,llama3.2:1b` | Danh sách model tải nền khi container khởi động. |
| `LOCAL_MODEL` | `qwen2.5:1.5b` | Model mặc định cho Agent A ở provider `ollama`. |
| `CRITIC_MODEL` | `llama3.2:1b` | Model mặc định cho Agent B ở provider `ollama`. |
| `DEFAULT_VERIFICATION_MODE` | `standard` | Chế độ mặc định trên UI (`fast` / `standard` / `deep` / `auto`). |
| `MAX_CONCURRENT_REQUESTS` | `1` | Số request chạy song song tối đa. |
| `MAX_QUEUED_REQUESTS` | `8` | Độ dài hàng đợi tối đa trước khi trả HTTP `429`. |
| `RATE_LIMIT_PER_MINUTE` | `20` | Giới hạn request/phút trên mỗi IP (`0` để tắt). |
| `SANDBOX_TIMEOUT_SECONDS` | `8` | Timeout thực thi sandbox Python. |
| `ENABLE_API_DOCS` | `false` | Tắt `/docs`, `/redoc`, `/openapi.json` trên production (`true` khi dev local). |
| `CALIBRATOR_PATH` | *(trống)* | Đặt `data/models/calibrator_v1.json` để bật hiệu chuẩn Logistic. |

### Bảo mật phơi bày Backend khi triển khai công khai (Backend Exposure Hardening)
- **Tắt tài liệu API mặc định:** `/docs`, `/redoc`, `/openapi.json` bị tắt khi `ENABLE_API_DOCS=false`.
- **Ẩn thông tin nội bộ & lỗi thô:** Không trả URL nội bộ (`ollama_url`), đường dẫn file (`/api/feedback`), hoặc thông điệp exception thô trong `500`/`503` (lỗi chi tiết chỉ ghi log phía server kèm mã `error_id`).
- **Giới hạn tần suất theo IP:** Áp dụng đồng bộ cho `/api/ask`, `/api/ask/stream`, `/api/compare`, và `/api/feedback`.
- **Security Headers:** Gắn `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `X-Frame-Options: SAMEORIGIN`.

### Kiểm thử Docker cục bộ
```bash
docker build -t calibrated-consensus:latest .
docker run --rm -p 7860:7860 calibrated-consensus:latest
# Hoặc chế độ BYOK-only (giống Render):
docker run --rm -p 7860:7860 -e DISABLE_BUILTIN_OLLAMA=1 calibrated-consensus:latest
```
