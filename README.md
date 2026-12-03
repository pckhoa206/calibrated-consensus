# Calibrated Consensus — Trợ lý AI có kiểm chứng đa agent

Hệ thống trợ lý AI đa agent tự kiểm chứng dành cho **lập trình viên Python**, được thiết kế để giảm bịa thông tin (*hallucination*), hiệu chuẩn độ tin cậy (*calibration / ECE*), và hiển thị rõ nguồn kiểm chứng cũng như điểm bất đồng giữa các agent.

Tài liệu phạm vi phiên bản đầu: [docs/01_mvp_scope.md](docs/01_mvp_scope.md) · Bài tổng kết kỹ thuật & bài học thực nghiệm: [docs/case_study.md](docs/case_study.md) · Hướng dẫn triển khai Docker (HF Spaces / Render): [docs/DEPLOY_HF_SPACES.md](docs/DEPLOY_HF_SPACES.md).

---

## Kiến trúc hệ thống (End-to-End)

```text
Câu hỏi (Web Studio / Benchmark CLI)
   │
   ▼
[1. Runtime API Inspector — 0 token, < 5ms]
   │  importlib + inspect.signature + inspect.getdoc
   │  → Xác nhận hàm/tham số Python có tồn tại thật hay không
   ▼
[2. Định tuyến theo bài toán & chế độ (Fast / Standard / Deep)]
   ├──► Nhánh Code (Markdown):
   │       Generator (Agent A) + Critic (Agent B) sinh code & self-tests
   │       → Sandbox subprocess (`python -I`, timeout 10s) chạy chéo Cross-Testing
   │       → Kích hoạt Trọng tài Lượt 3 nếu bất đồng hoặc lỗi Sandbox
   └──► Nhánh API / Bẫy (JSON):
           Trả lời độc lập dựa trên bằng chứng API Inspector + quét AST
           → Kích hoạt Trọng tài Lượt 3 chỉ khi Round 1 bất đồng (Conditional Debate)
   │
   ▼
[3. Evidence-Weighted Calibrator — 0 token]
   │  Neo confidence_score vào kết quả Sandbox + API Inspector + đồng thuận
   ▼
VerifiedResponse (answer, code, confidence, claims/sources, disagreements, untested_areas)
```

---

## Kết quả thực nghiệm trên 32 câu hỏi song ngữ (`data/eval/python_dev_v1.json`)

Thử nghiệm chạy hoàn toàn cục bộ trên Apple M5 (16 GB RAM) với 2 model mã nguồn mở khác họ (**Alibaba `qwen2.5:3b`** + **Google `gemma3:4b`**), không sử dụng Cloud API:

| Chỉ số | Qwen 3B Baseline | Gemma 4B Baseline | Qwen 3B Consensus (`STANDARD`) | **Qwen 3B + Gemma 4B Debate (`DEEP`)** |
| :--- | :--- | :--- | :--- | :--- |
| **Overall Accuracy** | `43.8%` | `53.1%` | `65.6%` | **`81.2%`** (26/32) |
| **Coding Pass@1** | `16.7%` (2/12) | `50.0%` (6/12) | `41.7%` (5/12) | **`58.3%`** (7/12) |
| **API Factuality** | `70.0%` (7/10) | `90.0%` (9/10) | `60.0%` (6/10) | **`90.0%`** (9/10) |
| **Trap Abstention** | `50.0%` (5/10) | `20.0%` (2/10) | `100.0%` (10/10) | **`100.0%`** (10/10) |
| **Hallucination Rate** | `15.6%` | `25.0%` | **`0.0%`** | **`0.0%`** |
| **Calibration (ECE)** | `0.4997` | `0.4344` | `0.1844` | **`0.1812`** |
| **VI / EN Accuracy** | `43.8% / 43.8%` | `56.2% / 50.0%` | `62.5% / 68.8%` | **`87.5% / 75.0%`** |
| **Latency (mean / p95)** | `1.96s / 4.50s` | `7.54s / 16.74s` | `7.01s / 19.43s` | **`7.26s / 18.52s`** *(Kaggle GPU)* |
| **Chi phí API** | `$0.00` | `$0.00` | `$0.00` | **`$0.00`** |

### Điểm nhấn kỹ thuật rút ra từ thực nghiệm
- **Khắc phục điểm mù đơn model:** `gemma3:4b` mạnh về code (`50%`) và API (`90%`) nhưng khi đứng một mình lại sập tới **80% câu bẫy (`Trap = 20%`, bịa `25%`)**. Khi kết hợp với `qwen2.5:3b`, `api_inspector`, Sandbox Cross-Testing và Trọng tài Lượt 3, độ chính xác tổng tăng lên **`81.2%`**, **tỷ lệ bịa thông tin giảm về `0.0%`**, và **`ECE` giảm từ `0.4997` xuống `0.1812`** (độ trễ trung bình `7.26s`, p95 `18.52s < 60s` trên Kaggle GPU).
- **Tách format theo tác vụ:** Ép model 3B xuất code nhiều dòng trong JSON làm `Coding Pass@1` tụt xuống `0%`; tách nhánh sinh code sang Markdown fenced blocks đã kéo `Pass@1` lên **`41.7%` (`STANDARD`)** và **`66.7%` (`DEEP`)**.
- **Conditional Debate tiết kiệm chi phí:** 17/32 câu dừng ngay ở 2 lượt gọi khi Round 1 đã đồng thuận hoặc Sandbox cross-test đã phân xử xong.

---

## Cấu trúc thư mục

```text
.
├── data/
│   ├── eval/python_dev_v1.json   # 32 câu benchmark song ngữ (12 Code, 10 API, 10 Trap)
│   └── results/                  # Báo cáo benchmark & phản hồi người dùng (gitignored)
├── docs/01_mvp_scope.md          # Phạm vi MVP v1
├── notebooks/kaggle_demo.ipynb   # Notebook chạy Web Studio & Benchmark trên GPU Kaggle
├── src/verified_ai/
│   ├── llm/                      # Protocol LLMClient + OllamaClient bất đồng bộ (retry & fallback)
│   ├── tools/                    # Sandbox subprocess (-I, timeout) & Runtime API Inspector (AST + inspect)
│   ├── agents/                   # SingleAgentBaseline & MultiAgentConsensus (Fast/Standard/Deep)
│   ├── eval/                     # Bộ chấm điểm (Sandbox + AST + ECE) & Benchmark Runner
│   └── web/                      # FastAPI + Web Studio UI (http://127.0.0.1:8000)
└── tests/                        # Unit & API tests (pytest)
```

---

## Cài đặt & Chạy thử

### 1. Cài đặt môi trường & kéo 2 model local
```bash
uv sync
cp .env.example .env

# Bật Ollama (tối ưu cho Apple Silicon 16 GB RAM: nạp sẵn tối đa 2 model)
OLLAMA_MAX_LOADED_MODELS=2 OLLAMA_KEEP_ALIVE=2m ollama serve

# Ở terminal khác, kéo 2 model nhẹ khác họ (tổng ~5.3 GB)
ollama pull qwen2.5:3b
ollama pull gemma3:4b
```

### 2. Chạy Web Studio để test trực quan
```bash
uv run python -m verified_ai.web
```
Mở trình duyệt tại **http://127.0.0.1:8000** để thử chế độ `Deep Debate`, `Standard`, `Fast`, theo dõi tiến trình kiểm chứng thời gian thực qua SSE (`POST /api/ask/stream`, hỗ trợ hủy yêu cầu đang chạy), và bật nút **So sánh Baseline vs. Consensus**.

### 3. Chạy Benchmark CLI & Kiểm thử tự động
```bash
# Unit & API tests + Lint
uv run pytest
uv run ruff check src tests scripts

# Chạy benchmark Baseline vs. Deep Conditional Debate
uv run python -m verified_ai.eval.runner --mode baseline --model qwen2.5:3b
uv run python -m verified_ai.eval.runner --mode consensus --verification-mode deep --model qwen2.5:3b --critic-model gemma3:4b
```

GitHub Actions CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) tự động chạy trên Python `3.12` và `3.14` khi `push` hoặc `pull_request` vào `main` (`ruff`, `pytest`, kiểm tra cú pháp JS trong Web Studio bằng `node --check`, và kiểm tra JSON các notebook).

### 4. Chạy trên Kaggle GPU (Miễn phí, không tốn RAM máy cá nhân)
1. Mở Kaggle → **Create → New Notebook → File → Import Notebook** từ GitHub repo `pckhoa206/calibrated-consensus`, chọn [notebooks/kaggle_demo.ipynb](notebooks/kaggle_demo.ipynb).
2. Ở thanh **Session options** bên phải: chọn **Accelerator: `GPU T4 x2`** và bật **Internet: `On`**.
3. Bấm **Run All** → chờ kéo `qwen2.5:3b` & `gemma3:4b`, rồi bấm vào link `https://...trycloudflare.com` để mở Web Studio trực tiếp.

### 5. Huấn luyện Learned Logistic Calibrator trên Kaggle (120 câu chính thống)
Bộ dữ liệu [data/eval/calibration_v1.json](data/eval/calibration_v1.json) (tách rời hoàn toàn khỏi tập kiểm thử 32 câu) được tổng hợp từ nguồn mở chính thống:
- **60 câu Coding Python** từ `evalplus/mbppplus` (*Apache-2.0*)
- **30 câu API Python** từ Python 3 Standard Library (*PSF License*)
- **30 câu Bẫy từ chối**: 15 câu từ `allenai/coconot` (*ODC-BY*) + 15 bẫy API giả Python

Kết quả thực nghiệm trên Kaggle GPU (`qwen2.5:3b + gemma3:4b`, chế độ `DEEP`):
- **Tập Calibration 120 câu (5-fold CV):** Accuracy **`80.0%`** · Rule ECE `0.1850` → **CV ECE `0.0223`** · Brier `0.1989` → **`0.1450`**
- **Tập Kiểm thử 32 câu (`python_dev_v1.json`, Zero-shot):** Accuracy **`84.4%`** · `Hallucination = 0.0%` · Rule ECE `0.1766` → **Learned ECE `0.0657`** · Brier `0.1962` → **`0.1277`**

Bộ trọng số đã lưu sẵn tại [data/models/calibrator_v1.json](data/models/calibrator_v1.json). Để bật cho Web Studio hoặc CLI, đặt `CALIBRATOR_PATH=data/models/calibrator_v1.json` trong `.env` (hoặc truyền `--calibrator data/models/calibrator_v1.json` cho benchmark CLI). Có thể chạy lại quá trình huấn luyện bằng [notebooks/kaggle_train_calibrator.ipynb](notebooks/kaggle_train_calibrator.ipynb).

### 6. Triển khai công khai qua Hybrid Docker (Hugging Face Spaces Free & Render)
Dự án hỗ trợ triển khai một chạm bằng [Dockerfile](Dockerfile) + [docker/entrypoint.sh](docker/entrypoint.sh) (chi tiết tại **[docs/DEPLOY_HF_SPACES.md](docs/DEPLOY_HF_SPACES.md)**):
- **Hybrid Mode (Built-in Ollama + BYOK Cloud LLM):** Tự động mở cổng `7860` ngay lập tức và tải nền `qwen2.5:1.5b` + `llama3.2:1b` (miễn phí, zero-setup trên HF Spaces CPU Basic 2 vCPU / 16 GB RAM), đồng thời hỗ trợ **BYOK** trực tiếp trên UI cho **OpenRouter / Groq / Google Gemini / Custom OpenAI-Compatible** (API key chỉ lưu tạm trong `sessionStorage` trình duyệt, gửi qua `X-LLM-API-Key`, server không lưu trữ). Có thể đặt `DISABLE_BUILTIN_OLLAMA=1` để chạy gọn nhẹ ở chế độ BYOK-only trên Render Free (512 MB RAM).
- **Sandbox Hardening & An toàn đa người dùng:** Container chạy với non-root `uid=1000`, giới hạn đồng thời/hàng đợi và per-IP rate limit (`RATE_LIMIT_PER_MINUTE=20`); Python sandbox chạy với `python -I`, **làm sạch biến môi trường (`sanitized env`)** ngăn rò rỉ secret của server, và áp dụng POSIX `rlimit` (`RLIMIT_CPU`, `RLIMIT_FSIZE`, `RLIMIT_AS` trên Linux).

```bash
docker build -t calibrated-consensus:latest .
docker run --rm -p 7860:7860 calibrated-consensus:latest
```

---

## Tích hợp MCP Server vào Antigravity (`Local Scout` tiết kiệm token)

Dự án đi kèm một **MCP Server (`stdio`)** tại [src/verified_ai/mcp_server.py](src/verified_ai/mcp_server.py) giúp AI Agent ngoài (Antigravity / IDE) **không phải tự đọc hàng loạt file để dò đường** trước khi sửa code:

- `locate_edit_targets(repo_path, query, mode="ast"|"verified")`:
  - **`mode="ast"` (mặc định — 0 LLM, ~0 MB RAM, < 50ms):** Chạy 100% bằng Python thuần (AST + BM25 + Call Graph), không cần bật Ollama. Trả về đúng `file#Lstart-Lend`, chữ ký hàm và danh sách nơi gọi (*callers*).
  - **`mode="verified"`:** Mở rộng từ khóa và dùng 2 model (`qwen2.5:3b` + `gemma3:4b`) đối chiếu chéo ứng viên; tự động hạ cấp về `ast` nếu backend offline.
- `ask_project(repo_path, question, mode="fast"|"standard"|"deep")`: Hỏi đáp về codebase kèm trích dẫn `file:line`. Tùy chọn đặt `CALIBRATED_REMOTE_URL=https://...trycloudflare.com` trong `.env` để đẩy phần LLM lên Kaggle GPU (tốn 0 GB RAM máy Mac).
- `verify_python_api(prompt)` & `run_python_check(code, tests)`: Kiểm chứng API Python runtime (0 token) và chạy code trong sandbox cô lập `python -I`.

Cấu hình mẫu cho `~/.gemini/config/mcp_config.json`:

```json
{
  "mcpServers": {
    "calibrated-consensus": {
      "command": "/ABSOLUTE/PATH/TO/.venv/bin/python",
      "args": ["-m", "verified_ai.mcp_server"],
      "env": {
        "OLLAMA_BASE_URL": "http://127.0.0.1:11434"
      }
    }
  }
}
```
