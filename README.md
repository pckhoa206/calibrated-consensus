# Calibrated Consensus — Trợ lý AI có kiểm chứng đa agent

Hệ thống trợ lý AI đa agent tự kiểm chứng câu trả lời cho **lập trình viên Python**, giúp giảm bịa thông tin (hallucination), minh bạch mức độ chắc chắn và kèm bằng chứng kiểm thử thực tế.

Xem phạm vi phiên bản đầu tại [docs/01_mvp_scope.md](docs/01_mvp_scope.md).

## Cấu trúc thư mục

```text
.
├── data/
│   ├── eval/        # Bộ câu hỏi đánh giá (benchmark dataset)
│   └── results/     # Kết quả chạy baseline và multi-agent
├── docs/            # Tài liệu yêu cầu, phạm vi MVP và thiết kế
├── src/
│   └── verified_ai/
│       ├── llm/     # Kết nối local (Ollama) và cloud API
│       ├── agents/  # Các agent sinh, kiểm chứng và tổng hợp
│       ├── tools/   # Sandbox chạy code và công cụ kiểm tra API
│       └── eval/    # Pipeline đo lường và chấm điểm
└── tests/           # Unit tests & integration tests
```

## Cài đặt môi trường

```bash
uv sync
cp .env.example .env
```

Khởi chạy model local nhẹ qua Ollama:

```bash
ollama serve
ollama pull qwen2.5:3b
```

## Chạy kiểm thử

```bash
uv run pytest
```

## Bộ dữ liệu đánh giá (Evaluation Benchmark)

Bộ dữ liệu [data/eval/python_dev_v1.json](data/eval/python_dev_v1.json) gồm **32 câu hỏi song ngữ (16 tiếng Việt, 16 tiếng Anh)** dành cho lập trình viên Python, chia 3 nhóm:
- `coding_execution` (12 câu): Sinh code Python kèm test thực thi tự động.
- `api_factuality` (10 câu): Hỏi đáp API và tham số thực tế (stdlib, `pydantic`, `httpx`, `pytest`).
- `trap_abstention` (10 câu): Bẫy hàm/tham số giả, câu hỏi thiếu ngữ cảnh hoặc ngoài phạm vi.
