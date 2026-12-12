# Hướng dẫn chạy Full mMARCO (~8.84M Passages) cho Q-SEA trên Google Colab NVIDIA L4 (24 GB VRAM)

Tài liệu này hướng dẫn chi tiết từ đầu đến cuối cách chạy benchmark **Full mMARCO** (toàn bộ **~8.84 triệu đoạn văn tiếng Anh MS MARCO**, tập `train` chính thức cho Stage A/B/C và toàn bộ `dev.small` chia rời rạc thành `dev`/`test`, khởi đầu với tiếng Việt `vi` và mở rộng dễ dàng sang `ja`, `ar` bằng backbone `intfloat/multilingual-e5-large`) trên **Google Colab L4 GPU (24 GB VRAM)**.

---

## 1. Tóm tắt các điểm nghẽn 8.84M đã được audit & xử lý trong repo

Trước khi chạy trên Colab L4, toàn bộ pipeline đã được nâng cấp để **không tràn RAM**, **không mất tiến độ khi Colab ngắt kết nối**, và **giữ tìm kiếm Top-K chính xác 100% (exact inner-product)** đồng nhất giữa Q-SEA và mọi baseline:

1. **Chống tràn RAM khi đọc 8.84M văn bản & ID (`mmarco.py`, `01_prepare_data.py`, `io.py`):**
   - Không nạp cả 8.84M chuỗi văn bản vào Python `dict` hay ghi 8.84M ID vào 1 file JSON khổng lồ (~500 MB JSON).
   - Thay bằng `iter_tsv_shards()` đọc tuần tự từng shard `200,000` đoạn văn và lưu `ShardedEmbeddingStore` (`shard_XXXXX.npy` FP16 + `shard_XXXXX_ids.txt` gọn nhẹ + `shard_XXXXX.done` atomic).
2. **Sharded Encoding có thể Resume (`encoder.py`, `02_encode_and_mine.py`):**
   - Toàn bộ 8.84M đoạn văn được chia thành **~45 shard** (`200,000` đoạn/shard, ~`409 MB` FP16/shard, tổng ~`18.1 GB`).
   - Mỗi shard ghi nguyên tử (`*.tmp` → `os.replace`) và **tự đồng bộ ngay sang Google Drive (`sync_dir`)** sau khi hoàn tất từng shard. Nếu Colab bị disconnect giữa chừng, lần chạy lại sẽ tự động bỏ qua các shard đã có `.done` (hoặc khôi phục từ Drive) mà không encode lại.
   - Hỗ trợ **dùng chung corpus shards (`shared_corpus_shards`)** giữa `vi`, `ja`, `ar` — chỉ cần encode 8.84M đoạn văn tiếng Anh **duy nhất 1 lần**.
3. **Tìm kiếm Top-K chính xác 100% không cần 36 GB RAM (`index.py`):**
   - `faiss.IndexFlatIP(1024)` cho 8.84M vector FP32 cần `36.2 GB RAM` (dễ OOM trên Colab).
   - Bổ sung `ShardedCorpusIndex` (`index_type: chunked_exact_gpu`): stream từng chunk `100,000` vector FP16 (~200 MB) lên GPU L4, tính tích vô hướng chính xác trên Tensor Core và trộn Top-K toàn cục → **Peak RAM < 1.5 GB, Peak VRAM < 1.5 GB, kết quả chính xác 100% y hệt `IndexFlatIP`** (đã có unit test kiểm chứng trùng khớp tuyệt đối), tốc độ chỉ ~5–8 giây cho 1,000 query trên L4.
   - Ngoài ra cũng hỗ trợ `index_type: sq_fp16` (`faiss.IndexScalarQuantizer(QT_fp16)`, ~18.1 GB RAM) nếu muốn index trong RAM.
   - Stages 04–07 dùng `ShardedEmbeddingStore.extract_subset(...)` trích đúng các doc positive + hard negative vào cache gọn nhẹ `active_corpus_subset.npy` (< 1 GB RAM) thay vì nạp cả 8.84M dòng.
4. **Chuẩn hoá tách tập chính thức & Anti-Leakage (`mmarco.py`, `01_prepare_data.py`):**
   - `split_mode: "official_train_dev"` lấy `train` hoàn toàn từ tập `train` chính thức + `triples.train.ids.small.tsv`, loại trừ tuyệt đối toàn bộ `query_id` của `dev.small` trước khi lấy mẫu; và chia toàn bộ `6,980` query của `dev.small` theo `query_id` thành `dev` (`3,490`) và `test` (`3,490`) rời rạc hoàn toàn (`train ∩ dev = train ∩ test = dev ∩ test = ∅`).
5. **Tối ưu GPU NVIDIA L4 (`encoder.py`, `qsea.py`):**
   - Hỗ trợ `torch.amp.autocast("cuda", dtype=torch.bfloat16)` (tận dụng native BF16 Tensor Core trên kiến trúc Ada Lovelace SM 8.9 của L4, tránh overflow FP16) kết hợp `torch.inference_mode()` và **length-sorted batching** trong từng shard.
   - Bổ sung `dropout: 0.1` tùy chọn vào `QSEAModule` (0 tham số học thêm → giữ nguyên chính xác `279,105` tham số cho Single-Gate và `279,362` cho Two-Gate).

---

## 2. Yêu cầu chuẩn bị & Ước lượng tài nguyên / thời gian

### Checklist trước khi bắt đầu
- **Google Colab Runtime:** Chọn `Runtime -> Change runtime type -> Hardware accelerator: L4 GPU` (24 GB VRAM, cần Colab Pro / Compute Units).
- **Dung lượng Google Drive trống:**
  - **Cần tối thiểu `25 GB` trống trên Google Drive** để lưu lâu dài toàn bộ 45 FP16 corpus shards (`~18.1 GB`) + outputs/checkpoints cho `vi` (`~1.5–2 GB`).
  - > **Lưu ý quan trọng:** Tài khoản Google Drive miễn phí (`15 GB`) **không đủ** chứa đủ 45 shard (`18.1 GB`). Bạn cần gói Google One (100 GB+) nếu muốn đồng bộ toàn bộ shards lên Drive; nếu Drive < 22 GB, chỉ đồng bộ `outputs/mmarco_e5_full_colab_l4/vi/` (~1.5 GB) và cân nhắc upload `shared_corpus_shards` lên Hugging Face Dataset Repo riêng hoặc Google Cloud Storage.
- **Ổ đĩa SSD cục bộ trên Colab (`/content`):** Cần ~`26–28 GB` (`2.9 GB` file `english_collection.tsv` + `2.24 GB` weights `multilingual-e5-large` + `18.1 GB` FP16 shards + `~2 GB` queries/checkpoints). Colab L4 thường cấp ~200 GB SSD nên rất dư dả.
- **Hugging Face Token (khuyên dùng):** Tạo Free HF Read Token để tăng tốc tải và tránh rate-limit ẩn danh (`export HF_TOKEN="hf_..."`).

### Ước lượng thời gian & bộ nhớ trên NVIDIA L4 (`configs/mmarco_e5_full_colab_l4.yaml`)

| Giai đoạn | Thời gian ước tính (L4) | Peak VRAM | Peak RAM | Dung lượng đĩa mới |
|---|---:|---:|---:|---:|
| Stage 01 (`01_prepare_data.py`, `n_train=50k`, full `dev.small`) | ~1–2 phút | 0 GB | ~1.5 GB | ~50 MB |
| Stage 02 — Encode **8.84M passages** (45 shards × 200k, `bf16`, `bs=128`) | **~3.0 – 5.0 giờ** (~4–6.5 phút/shard) | ~3–4 GB | ~3–5 GB | **~18.1 GB** (FP16 shards) + 2.9 GB raw TSV |
| Stage 02 — Encode queries (`50k` train + `6,980` dev.small × 2 ngôn ngữ) | ~1.5–2.5 phút | ~2 GB | ~2 GB | ~230 MB |
| Stage 02 — Mine Hard Negatives (`50k` train + `3,490` dev trên 8.84M bằng `chunked_exact_gpu`) | ~2–4 phút | ~1.5 GB | ~2 GB | ~20 MB |
| Stages 03 → 04 → 05 (Stage A + Stage B + Feasibility Check trên `dev=3,490`) | ~1.5–3 phút | ~1.5 GB | ~2 GB | ~300 MB (`active_corpus_subset`) |
| Stage 06 (`Q-SEA Single-Gate` + `Two-Gate`, 3 seeds, `50k` train) | ~12–25 phút | ~1.5 GB | ~2.5 GB | ~15 MB |
| Stage 07 (Toàn bộ Baselines × 3 seeds) | ~25–45 phút | ~1.5 GB | ~2.5 GB | ~40 MB |
| Stage 08 (Đánh giá `test=3,490` trên 8.84M + 10,000 paired bootstrap + Holm) | ~4–8 phút | ~1.5 GB | ~2 GB | ~5 MB |

> **Mở rộng sang `ja` và `ar`:** Chỉ cần mở comment `- ja`, `- ar` trong `configs/mmarco_e5_full_colab_l4.yaml`. Vì `encoding.corpus_cache_dir` dùng chung `shared_corpus_shards`, bạn **không phải encode lại 8.84M đoạn văn** (tiết kiệm 3–5 giờ cho mỗi ngôn ngữ!).

---

## 3. Bước 0 — Push code mới từ máy Windows lên GitHub

Chạy trong PowerShell trên máy Windows tại `E:\Q-SEA\q-sea`:

```powershell
Set-Location 'E:\Q-SEA\q-sea'
.\.venv\Scripts\pytest.exe -v
git status
git add .gitignore configs/mmarco_e5_full_colab_l4.yaml docs/COLAB_FULL_MMARCO_GUIDE.md notebooks/qsea_full_mmarco_colab_l4.ipynb scripts/ src/ tests/
git commit -m "Support full 8.84M mMARCO sharded encoding, exact chunked GPU search, and Colab L4 workflow"
git push origin main
```

---

## 4. Các Cell chạy tuần tự trên Google Colab L4

Bạn có thể mở trực tiếp notebook có sẵn [notebooks/qsea_full_mmarco_colab_l4.ipynb](../notebooks/qsea_full_mmarco_colab_l4.ipynb) trên Colab, hoặc copy từng khối lệnh dưới đây.

### Cell 1 — Kiểm tra phần cứng L4, RAM & dung lượng SSD
```bash
!nvidia-smi
!free -h
!df -h /content
```

### Cell 2 — Mount Google Drive & kiểm tra dung lượng trống Drive
```python
from google.colab import drive
drive.mount("/content/drive")

import shutil
du = shutil.disk_usage("/content/drive/MyDrive")
print(f"Google Drive free: {du.free / 1e9:.2f} GB / total: {du.total / 1e9:.2f} GB")
assert du.free / 1e9 >= 22.0, (
    "Canh bao: Drive con duoi 22 GB! Hay giai phong Drive hoac tat sync_dir cho 18.1 GB shards."
)
```

### Cell 3 — Clone repo & cài đặt dependency (KHÔNG ghi đè CUDA PyTorch của Colab)
```bash
%cd /content
!rm -rf /content/q-sea
!git clone https://github.com/phamquocanh149/VGM_SEA_TEST.git /content/q-sea
%cd /content/q-sea

# Chi cai cac goi thieu, giu nguyen torch+cuda cua Colab!
!pip install -q faiss-cpu pyyaml tqdm huggingface_hub transformers scipy
!pip install -q --no-deps --no-build-isolation -e .

# Kiem tra nhanh CUDA + FAISS + pytest
!python -c "import torch, faiss, qsea; print('Torch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0)); print('FAISS:', faiss.__version__)"
!pytest -q
```

### Cell 4 — Tạo cấu hình runtime Colab có bật `sync_dir` về Google Drive
> **Quy tắc vàng chống chậm Drive I/O:** Luôn đọc/ghi memmap và cache trên **SSD cục bộ `/content`**; chỉ để `sync_dir` tự động copy từng shard hoàn chỉnh sang Google Drive sau mỗi ~5 phút.

```python
import os, yaml
from pathlib import Path

os.environ["HF_HOME"] = "/content/hf_cache"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
# Tuy chon: dien HF token de tai nhanh hon
# os.environ["HF_TOKEN"] = "hf_..."

DRIVE_ROOT = Path("/content/drive/MyDrive/QSEA_Full_mMARCO")
DRIVE_SHARDS = DRIVE_ROOT / "shared_corpus_shards"
DRIVE_SHARDS.mkdir(parents=True, exist_ok=True)

cfg = yaml.safe_load(Path("/content/q-sea/configs/mmarco_e5_full_colab_l4.yaml").read_text(encoding="utf-8"))
cfg["data"]["hf_cache_dir"] = "/content/hf_cache"
cfg["encoding"]["sync_dir"] = str(DRIVE_SHARDS)

runtime_cfg_path = Path("/content/q-sea/configs/mmarco_e5_full_colab_l4_runtime.yaml")
runtime_cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
print("Da tao runtime config:", runtime_cfg_path)
print("Auto-sync shards ->", cfg["encoding"]["sync_dir"])
```

---

### Phase 1 — Chuẩn bị tập dữ liệu & Encode 8.84M passages (Resumable) + Mine Hard Negatives

#### Cell 5 — Stage 01 (`01_prepare_data.py`) + Backup splits lên Drive
```bash
%cd /content/q-sea
!HF_HOME=/content/hf_cache HF_HUB_DISABLE_XET=1 python scripts/01_prepare_data.py \
  --config configs/mmarco_e5_full_colab_l4_runtime.yaml

!mkdir -p /content/drive/MyDrive/QSEA_Full_mMARCO/vi
!rsync -ah --progress /content/q-sea/outputs/mmarco_e5_full_colab_l4/vi/splits.json \
  /content/q-sea/outputs/mmarco_e5_full_colab_l4/vi/manifest.json \
  /content/drive/MyDrive/QSEA_Full_mMARCO/vi/
```

#### Cell 6 — Stage 02 (`02_encode_and_mine.py`: Encode 8.84M có checkpoint từng shard & Mine Hard Negatives)
```bash
%cd /content/q-sea
!HF_HOME=/content/hf_cache HF_HUB_DISABLE_XET=1 python scripts/02_encode_and_mine.py \
  --config configs/mmarco_e5_full_colab_l4_runtime.yaml

# Dong bo query embeddings + hard negatives + encoding_stats sang Drive
!rsync -ah --progress /content/q-sea/outputs/mmarco_e5_full_colab_l4/vi/ \
  /content/drive/MyDrive/QSEA_Full_mMARCO/vi/
```

---

### Phase 2 — Feasibility Gate (Stage 03 → 04 → 05)

#### Cell 7 — Chạy Stages 03, 04, 05 & Kiểm tra Feasibility Report trước khi huấn luyện Stage C
```bash
%cd /content/q-sea
!python scripts/03_fit_stage_a.py --config configs/mmarco_e5_full_colab_l4_runtime.yaml
!python scripts/04_build_stage_b_oracle.py --config configs/mmarco_e5_full_colab_l4_runtime.yaml
!python scripts/05_feasibility_check.py --config configs/mmarco_e5_full_colab_l4_runtime.yaml

# Backup Stage A/B & Feasibility sang Drive
!rsync -ah --progress /content/q-sea/outputs/mmarco_e5_full_colab_l4/ \
  --exclude 'shared_corpus_shards' \
  /content/drive/MyDrive/QSEA_Full_mMARCO/
```

#### Cell 8 — Xem nhanh kết quả Feasibility Gate (Quyết định có tiếp tục Stage C)
```python
import json
from pathlib import Path
from IPython.display import Markdown, display

root = Path("/content/q-sea/outputs/mmarco_e5_full_colab_l4")
sweep = json.loads((root / "vi" / "stage_a_rank_sweep.json").read_text(encoding="utf-8"))
print("Stage A Rank Sweep:", json.dumps(sweep, indent=2))
display(Markdown((root / "feasibility_report.md").read_text(encoding="utf-8")))
```
**Tiêu chí kiểm tra trước khi chạy Phase 3:**
1. `Selective Linear Oracle` và `Selective Cosine-Greedy Oracle` phải vượt rõ `Frozen Source`, `Mean Shift`, `Low-Rank Oracle`, và `Alignment-Only Oracle`.
2. Trên `n_train = 50,000` (lớn gấp ~50 lần $D=1024$), kiểm tra `Ridge R^2 > 0`, `MLP R^2 > 0`, và `Sign Accuracy > 0.65`.

---

### Phase 3 — Huấn luyện Q-SEA (Single-Gate & Two-Gate), Baselines & Đánh giá thống kê

#### Cell 9 — Stage 06 (`06_train_qsea.py --gate-mode both`, 3 seeds)
```bash
%cd /content/q-sea
!python scripts/06_train_qsea.py \
  --config configs/mmarco_e5_full_colab_l4_runtime.yaml \
  --gate-mode both

!rsync -ah /content/q-sea/outputs/mmarco_e5_full_colab_l4/vi/checkpoints/ \
  /content/drive/MyDrive/QSEA_Full_mMARCO/vi/checkpoints/
```

#### Cell 10 — Stage 07 (`07_train_baselines.py`, toàn bộ baselines × 3 seeds)
```bash
%cd /content/q-sea
!python scripts/07_train_baselines.py \
  --config configs/mmarco_e5_full_colab_l4_runtime.yaml

!rsync -ah /content/q-sea/outputs/mmarco_e5_full_colab_l4/vi/checkpoints/ \
  /content/drive/MyDrive/QSEA_Full_mMARCO/vi/checkpoints/
```

#### Cell 11 — Stage 08 (`08_evaluate_and_test.py`: Evaluation trên `test=3,490` × 8.84M + 10,000 Bootstrap + Holm-Bonferroni) & Sync cuối
```bash
%cd /content/q-sea
!python scripts/08_evaluate_and_test.py \
  --config configs/mmarco_e5_full_colab_l4_runtime.yaml \
  --gate-mode both

# Dong bo toan bo bao cao & checkpoints cuoi cung len Google Drive
!rsync -ah --progress /content/q-sea/outputs/mmarco_e5_full_colab_l4/ \
  --exclude 'shared_corpus_shards' \
  /content/drive/MyDrive/QSEA_Full_mMARCO/
```

#### Cell 12 — Hiển thị bảng kết quả cuối cùng
```python
from pathlib import Path
from IPython.display import Markdown, display

report_path = Path("/content/q-sea/outputs/mmarco_e5_full_colab_l4/evaluation_report.md")
display(Markdown(report_path.read_text(encoding="utf-8")))
```

---

## 5. Khôi phục sau khi Colab bị ngắt kết nối (Resume-After-Disconnect)

Nếu Colab bị timeout / reset giữa chừng (đặc biệt trong lúc đang chạy Stage 02 encode 45 shards):

1. Chạy lại **Cell 1 → Cell 2 → Cell 3 → Cell 4** (mount Drive, clone repo, cài deps, tạo runtime config).
2. Chạy cell **Restore từ Google Drive** dưới đây:

```bash
!mkdir -p /content/q-sea/outputs/mmarco_e5_full_colab_l4/shared_corpus_shards
!mkdir -p /content/q-sea/outputs/mmarco_e5_full_colab_l4/vi

# 1. Khoi phuc toan bo outputs/splits/checkpoints/hard_negatives cua 'vi'
!rsync -ah --progress /content/drive/MyDrive/QSEA_Full_mMARCO/vi/ \
  /content/q-sea/outputs/mmarco_e5_full_colab_l4/vi/

# 2. Khoi phuc cac shard corpus da hoan thanh (.npy, _ids.txt, .done) tu Drive ve SSD cuc bo
!rsync -ah --progress /content/drive/MyDrive/QSEA_Full_mMARCO/shared_corpus_shards/ \
  /content/q-sea/outputs/mmarco_e5_full_colab_l4/shared_corpus_shards/

# Kiem tra so shard da hoan thanh
!ls /content/q-sea/outputs/mmarco_e5_full_colab_l4/shared_corpus_shards/*.done | wc -l
```

3. Tiếp tục chạy **đúng cell đang dở** (ví dụ chạy lại **Cell 6: `02_encode_and_mine.py`**).
   - Nhờ `resume: true`, toàn bộ các shard đã có `.done` sẽ in `[encode_sharded] Skipping completed shard_XXXXX` và **chỉ encode tiếp từ shard chưa xong**!
   - Các file `queries_*.npy` và `hard_negatives_*.json` đã tồn tại cũng được tự động tái sử dụng.

---

## 6. Xử lý sự cố thường gặp (Troubleshooting)

1. **CUDA Out of Memory (OOM):**
   - Trong Stage 02 encoding: giảm `encoding.batch_size_passages` từ `128` → `64` (hoặc `max_length_doc` từ `256` → `192`).
   - Trong tìm kiếm `chunked_exact_gpu`: giảm `encoding.search_doc_chunk_size` từ `100000` → `50000`.
2. **Colab System RAM gần đầy:**
   - Đảm bảo config giữ `encoding.index_type: chunked_exact_gpu` (peak RAM < 1.5 GB), **không đổi về `flat_ip`** cho 8.84M (cần 36.2 GB RAM).
   - Không chạy nhiều script đồng thời trong cùng 1 notebook session; nếu cần, bấm `Runtime -> Restart session` giữa Phase 1 và Phase 3 rồi restore nhanh từ SSD/Drive.
3. **Hugging Face Xet Timeout / Rate Limit:**
   - Luôn giữ `HF_HUB_DISABLE_XET=1` (đã bật mặc định trong code, vẫn nên export trong shell).
   - Thiết lập `HF_TOKEN` miễn phí từ Hugging Face để tránh bị giới hạn băng thông khi tải `english_collection.tsv` (`2.9 GB`) và `multilingual-e5-large` (`2.24 GB`).
4. **Google Drive I/O chậm hoặc treo khi ghi trực tiếp:**
   - **Tuyệt đối không đặt `output_dir` hay `corpus_cache_dir` trực tiếp nằm trong `/content/drive/...`!** Việc ghi memmap/FAISS trực tiếp lên FUSE mount của Google Drive chậm gấp 20–50 lần và dễ lỗi file.
   - Luôn compute trên `/content/q-sea/outputs/...` (local SSD) và chỉ dùng `sync_dir` / `rsync` để sao lưu từng shard hoàn chỉnh.
