# Case Study Kỹ thuật: Xây dựng Trợ lý AI Đa Agent tự kiểm chứng (`Calibrated Consensus`) với `$0.00` chi phí API

> **Tóm tắt 30 giây:** Dùng 2 model mã nguồn mở nhỏ khác họ (**Alibaba `qwen2.5:3b`** + **Google `gemma3:4b`**) chạy qua Ollama trên phần cứng cá nhân (Mac M5 16 GB / Kaggle T4), kết hợp **Sandbox cô lập (`python -I`)**, **Runtime API Inspector (`0` token)** và **Learned Logistic Calibration**:
> - Đẩy độ chính xác tổng từ **`43.8% – 53.1%`** (single-agent baseline) lên **`84.4%`** trên bộ benchmark song ngữ 32 câu (`python_dev_v1.json`).
> - Kéo tỷ lệ bịa thông tin (*Hallucination Rate*) từ **`15.6% – 25.0%`** về **`0.0%`** (`Trap Abstention = 100%`).
> - Kéo sai số hiệu chuẩn **ECE** từ **`0.4997`** (baseline) và **`0.1766`** (luật tay) xuống **`0.0657`** (*zero-shot transfer* sau khi train 5-fold CV trên 120 câu chính thống từ `evalplus/mbppplus` & `allenai/coconot`).

---

## 1. Bối cảnh & Ràng buộc thực tế

Khi hỏi đáp code với LLM, rủi ro lớn nhất không chỉ là *"trả lời sai"*, mà là **trả lời sai với giọng điệu cực kỳ chắc chắn** (*overconfidence*): bịa ra hàm không tồn tại trong thư viện chuẩn (như `os.path.safe_join`, `functools.retry`) hoặc viết đoạn code trông rất hợp lý nhưng gãy ngay ở trường hợp biên.

Thay vì dùng các Cloud LLM đắt tiền, bài toán đặt ra giới hạn chặt ngay từ đầu:
- **Chi phí API = `$0.00`:** Chỉ chạy 2 model nhẹ khác họ (`qwen2.5:3b` ~1.9 GB + `gemma3:4b` ~3.4 GB).
- **Trung thực & có kiểm chứng:** Phải chỉ rõ điểm bất đồng giữa các agent, không tự gắn nhãn `VERIFIED` nếu chưa có bằng chứng thực thi thật, và biết từ chối khi gặp câu bẫy / thiếu ngữ cảnh.
- **Tách dữ liệu chặt chẽ:** Giữ nguyên tập kiểm thử song ngữ VI/EN 32 câu ([data/eval/python_dev_v1.json](../data/eval/python_dev_v1.json)) làm tập *held-out*; mọi bước học trọng số calibration đều chạy trên tập 120 câu riêng biệt ([data/eval/calibration_v1.json](../data/eval/calibration_v1.json)).

---

## 2. Bốn bài học thực nghiệm (từ lỗi thật → giải pháp đo được)

### Bài học 1: Ép model 3B xuất code trong JSON khiến `Coding Pass@1` rớt về `0.0%`
- **Vấn đề gặp phải:** Ở lần thử nghiệm đầu tiên, mọi agent đều bị ép xuất chung 1 schema JSON (`{"answer": ..., "code": ...}`) với chế độ `format="json"` của Ollama. Kết quả: `qwen2.5:3b` vừa mất token để escape `\n` và dấu ngoặc kép cho code Python nhiều dòng, vừa dễ rơi vào vòng lặp token dẫn đến xuất `"code": null` trên toàn bộ 12 bài code (`Coding Pass@1 = 0.0%`).
- **Cách sửa:** Tách luồng theo tác vụ trong [consensus.py](../src/verified_ai/agents/consensus.py):
  - **Nhánh Code:** Xuất trực tiếp khối Markdown fenced (```` ```python ```` + ```` ```tests ````) rồi chạy thật trong subprocess cô lập `python -I`.
  - **Nhánh Q&A / Bẫy:** Giữ JSON gọn (`max_tokens=384`) + cơ chế retry tự bỏ `format="json"` nếu Ollama gặp lỗi 5xx.
- **Kết quả:** `Coding Pass@1` lập tức nhảy từ `0.0%` lên **`41.7%`** (`STANDARD`) và **`66.7%`** (`DEEP` với Sandbox Cross-Testing).

---

### Bài học 2: Model đơn lẻ "giỏi code" vẫn sập tới `80%` câu bẫy
Trên tập đối chứng 32 câu:
- `qwen2.5:3b` (Baseline): `Overall 43.8%`, `Coding 16.7%`, `Trap 50.0%`, `Hallucination 15.6%`, `ECE 0.4997`.
- `gemma3:4b` (Baseline): Mạnh hơn rõ ở code (`50.0%`) và API thật (`90.0%`), **nhưng lại sập tới 80% câu bẫy (`Trap Abstention = 20.0%`, `Hallucination = 25.0%`)** vì quá chiều người dùng khi gặp tên hàm giả.

**Giải pháp — *Heterogeneous Conditional Debate* + Tool Neo:**
1. **`API Inspector` (`0` token, `< 5ms`):** Dùng `importlib` + `inspect.signature` + `typing.get_overloads` kiểm tra trực tiếp trên runtime xem hàm/tham số Python có tồn tại thật hay không ([api_inspector.py](../src/verified_ai/tools/api_inspector.py)).
2. **Độc lập ở Round 1 (khử thiên kiến neo):** Ở chế độ `DEEP`, `qwen2.5:3b` và `gemma3:4b` giải độc lập song song rồi **test chéo trong Sandbox** (lấy test của A chạy trên code B và ngược lại).
3. **Trọng tài có điều kiện (Round 3):** Chỉ gọi Trọng tài khi 2 model bất đồng hoặc kết quả test chéo mâu thuẫn — câu rõ ràng dừng sớm ngay ở 2 lượt gọi.

*(Chèn ảnh chụp Web Studio so sánh Baseline bịa hàm `os.path.safe_join` vs. Deep Consensus tại đây)*
```markdown
<!-- ![Compare Baseline vs Deep Consensus](./images/compare_trap_demo.png) -->
```

---

### Bài học 3: Học trọng số Calibration giúp `ECE` giảm sâu ngay cả trên tập chưa từng thấy
Dù dùng `Sandbox` và `API Inspector`, bộ luật gán tay ban đầu (`0.85 / 0.70 / 0.35`) vẫn cho **`ECE = 0.1766`** trên tập 32 câu.

Thay vì chỉnh tay cảm tính trên 32 câu (rất dễ overfit), hệ thống tổng hợp **120 câu chính thống hoàn toàn tách rời** ([build_calibration_dataset.py](../scripts/build_calibration_dataset.py)):
- **60 bài code Python** từ `evalplus/mbppplus` (*Apache-2.0*, kiểm chứng 60/60 pass Sandbox).
- **30 câu API thật** từ Python 3 Standard Library (*PSF License*).
- **30 câu bẫy từ chối**: 15 câu từ `allenai/coconot` (*ODC-BY*) + 15 bẫy API giả.

Huấn luyện bộ **L2-regularized Logistic Calibration** trên 8 đặc trưng runtime + đồng thuận ([calibrator.py](../src/verified_ai/eval/calibrator.py)) trên GPU Kaggle (`notebooks/kaggle_train_calibrator.ipynb`):

| Tập đánh giá | Overall Accuracy | Hallucination | Rule ECE → **Learned ECE** | Rule Brier → **Learned Brier** |
| :--- | :--- | :--- | :--- | :--- |
| **Calibration 120 câu (5-fold CV)** | `80.0%` | `4.2%` | `0.1850` → **`0.0223`** | `0.1989` → **`0.1450`** |
| **Held-out 32 câu (Zero-shot)** | **`84.4%`** | **`0.0%`** | `0.1766` → **`0.0657`** | `0.1962` → **`0.1277`** |

Trọng số học được khớp với trực giác kỹ thuật: `agents_agree (+1.0078)` và `sandbox_passed (+0.5508)` mang trọng số dương mạnh nhất, trong khi `sandbox_failed (-0.6471)` bị phạt nặng, đồng thời vẫn giữ rào an toàn: code fail Sandbox hoặc bịa API không bao giờ được gắn nhãn `VERIFIED`.

---

### Bài học 4: Đánh giá thực chiến khi đóng gói thành MCP Server cho IDE / Agent
Hệ thống được đóng gói thành MCP Server chuẩn `stdio` ([mcp_server.py](../src/verified_ai/mcp_server.py)) với bộ dò AST + BM25 + Call Graph ([repo_scout.py](../src/verified_ai/tools/repo_scout.py)) để giảm token đọc code khi làm việc trong Antigravity. Kết quả test sống cho thấy một ranh giới rất rõ ràng:

- **Rất hiệu quả — Tầng 0-LLM (`locate_edit_targets(mode="ast")`, `verify_python_api`, `run_python_check`):** Chạy cục bộ `< 50ms`, tốn `0 MB` RAM LLM, giúp cắt **`~90% – 97%`** lượng token phải đọc ở các file lớn (như [index.html](../src/verified_ai/web/static/index.html) ~15.7K token hay [calibrator.py](../src/verified_ai/eval/calibrator.py) ~2.7K token).
- **Chưa phù hợp cho IDE ở v1 — `ask_project(mode="deep")`:** Test sống qua Kaggle tunnel mất **`~101 giây`** (chạm ngưỡng timeout 100s của Cloudflare) và lộ hiện tượng *context leakage* (gắn snippet code vào prompt chung khiến `api_inspector` / coding router quét nhầm vào code mẫu thay vì câu hỏi gốc).

*(Chèn ảnh chụp Web Studio giao diện chatbot mới tại đây)*
```markdown
<!-- ![Web Studio UI](./images/web_studio_hero.png) -->
```

---

## 3. Hướng phát triển v2 (nếu tiếp tục mở rộng nghiên cứu)
1. **Tách `question` và `retrieved_context`** trong `VerifiedResponse` pipeline để triệt tiêu *context leakage*.
2. **Dynamic Runtime Graph (theo hướng `arXiv:2603.22386`):** Dùng trực tiếp xác suất từ `LearnedCalibrator` để tự quyết định dừng sớm, chèn thêm 1 vòng `Self-Repair` khi Sandbox fail, hoặc gọi Trọng tài thay vì chạy cố định 3 lượt.
3. **`tree-sitter` + PageRank Call Graph** trong `repo_scout.py` để hỗ trợ đa ngôn ngữ (TS/JS, Go, Java).
