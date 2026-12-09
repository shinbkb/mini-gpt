# MiniGPT-Sys

Dự án xây dựng Decoder-Only Transformer từ đầu bằng PyTorch.
Project tự cài đặt Decoder-Only Transformer, Byte-Level BPE, Dense/MoE training,
KV Cache và benchmark hệ thống. Cấu hình mục tiêu hiện tại là Dense ~70M,
MoE-4 Top-2 ~119M total/~72M active, pretraining context 1024; M5 extends
context to 2048, M9 evaluates synthetic NIAH curriculum training, and M6 covers
both weight-only PTQ and hybrid native CUDA INT8 Linear inference. Older Kaggle
outputs from the 54M/context-512 configuration do not represent the current model.
Kế hoạch: [IMPLEMENTATION_PLAN_VI.md](IMPLEMENTATION_PLAN_VI.md).

## Cấu trúc

- `configs/`: cấu hình mục tiêu Dense và MoE.
- `src/`: tokenizer BPE, TinyStories Dataset, Dense GPT, trainer, KV cache và generation.
- `tests/`: CPU smoke, BPE, dữ liệu, model, causal mask, overfit và checkpoint.
- `notebooks/00_setup.ipynb` và `01_tokenizer.ipynb`: M0/M1 Kaggle.
- `notebooks/02_dense_gpt.ipynb`: huấn luyện/generate Dense GPT trên Kaggle.
- `experiments/`, `reports/`, `artifacts/`: thí nghiệm, báo cáo, output.

M3 benchmarks KV cache; M4 trains and compares Dense/MoE; M5 extends context;
M9 evaluates curriculum-trained NIAH retrieval; M6 evaluates weight-only PTQ and
native CUDA INT8 Linear inference. Results and limitations are documented in
`reports/` and the IEEE paper package under `paper/`.

## Web demo

The local Mint Glass web app offers text generation with Dense, MoE,
long-context, NIAH-curriculum, legacy weight-only INT8, and hybrid native CUDA
INT8 checkpoints; a synthetic NIAH trial; and visual summaries of saved
benchmarks. It loads one checkpoint at a time. Native INT8 runs CUDA INT8 GEMM in
49 Linear layers; embeddings, normalization, attention, softmax, and residual
operations remain FP32. It requires a CUDA GPU and a PyTorch build exposing
`torch._int_mm`; it does not run on CPU. The separate weight-only option
dequantizes weights to FP32 and is retained as a reference, not native inference.

After placing the downloaded Kaggle checkpoints under the expected `runs/` and
`reports/` paths (or setting the environment variables below), install the demo
dependencies and start the local app:

```bash
python -m pip install -r requirements-demo.txt
python demo_app.py
```

Open `http://127.0.0.1:7860`. The page is served from `web/index.html`; its
generation, NIAH, and report panels call the local Python backend. If the M9 run directory differs, set
`MINIGPT_NIAH_CHECKPOINT=/path/to/tier3_long/best.zip`. Other optional overrides:
`MINIGPT_DENSE_CHECKPOINT`, `MINIGPT_DENSE_M4_CHECKPOINT`, `MINIGPT_MOE_CHECKPOINT`,
`MINIGPT_LONG_CONTEXT_CHECKPOINT`, `MINIGPT_INT8_CHECKPOINT`,
`MINIGPT_NATIVE_INT8_CHECKPOINT`, `MINIGPT_TOKENIZER`, and
`MINIGPT_DEVICE=auto|cpu|cuda`. Benchmark reports can be viewed without CUDA;
text generation with the native INT8 checkpoint requires CUDA.

## Ubuntu — cài đặt và kiểm tra CPU

Yêu cầu Python >=3.11. Từ thư mục gốc repository:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'torch>=2.6,<3' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -c "import src; print('import src: OK')"
python -m src.environment --seed 42
python -m pytest -q
```

Nếu `.venv` đã có, chỉ activate và kiểm tra dependencies trước khi cài thêm.
GPU: cài bản PyTorch phù hợp driver/CUDA thay cho index CPU.
M0 không yêu cầu GPU. Lệnh environment in Python, phiên bản thư viện, seed,
CUDA build/availability, tên GPU và tổng VRAM nếu có. Seed áp dụng cho Python
và PyTorch, không cam kết kết quả bitwise giống nhau giữa mọi thiết bị.

## Kaggle

1. Commit và push M0 lên GitHub; lấy hash đầy đủ bằng `git rev-parse HEAD`.
2. Mở `notebooks/00_setup.ipynb`, điền `COMMIT_SHA` chứa M0.
3. Bật Internet nếu clone online. Notebook clone repository rồi checkout đúng
   commit, xác minh HEAD và chạy kiểm tra môi trường/tests qua module `src`.
4. GPU là tùy chọn trong M0; có thể dùng CPU. Không ghi token truy cập vào notebook.

Khi không có Internet: đóng gói source của commit đã chọn thành Kaggle Input,
đặt `OFFLINE_SOURCE` và `SOURCE_COMMIT` trong notebook. Dependencies phải có sẵn
hoặc cài trước từ wheelhouse local. Notebook copy source vào `/kaggle/working`,
không tải dependencies ở chế độ offline. Commit của gói offline do người đóng gói
khai báo; không coi đó là xác minh mật mã nội dung source.

Lưu output dưới `/kaggle/working/` và lưu Notebook Output/download trước khi kết
thúc phiên. `.gitignore` bỏ qua secrets, dữ liệu, cache và checkpoints; không
bỏ qua mã nguồn `src/data/`.

## M1 — TinyStories và byte-level BPE

M1 thêm `ByteLevelBPE`, reader TinyStories, `CausalLMDataset`, CLI chuẩn bị dữ
liệu, tests và notebook `01_tokenizer.ipynb`.

Cài requirements trong virtualenv (PyTorch CPU/CUDA cài theo máy):

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

Chuẩn bị dữ liệu online trên máy có Internet:

```bash
python -m src.data.prepare \
  --train-limit 20000 --validation-limit 1000 \
  --vocab-size 8000 --block-size 512 --require-full-vocab \
  --revision DATASET_COMMIT_SHA --output-dir artifacts
```

Tokenizer chỉ học từ train. Validation được encode riêng. Dùng hai file local
`--train-file train.jsonl --validation-file validation.jsonl` khi offline;
JSONL cần trường `text`, TXT phân tách truyện bằng dòng `<|endoftext|>`.
Không truyền cùng một file làm cả hai split. Output artifacts bị Git bỏ qua.
Corpus nhỏ có thể không tạo đủ 8.000 token; `--require-full-vocab` sẽ báo lỗi.

`notebooks/01_tokenizer.ipynb` clone và checkout commit đầy đủ, chạy tests rồi gọi
CLI từ `src`. Sau khi push code M1, điền `COMMIT_SHA`; để tái lập dữ liệu online,
điền `DATASET_REVISION`. Notebook không chứa lại thuật toán tokenizer.


## M4 — Mixture of Experts

`configs/moe.yaml` cấu hình 12 layer, context 1024, 4 expert, Top-2 routing và auxiliary loss
`0.01 * E * sum_i(f_i * P_i)`. `train.py` dùng cùng TinyStories token cache
với Dense, huấn luyện MoE từ đầu, lưu `runs/moe/{best,last}.pt` và metrics có
validation loss/PPL, throughput, VRAM, total/activated parameters, expert token
counts, utilization và router entropy.

CPU smoke (dùng token cache M1 và giảm số bước):

```bash
python train.py --config configs/moe.yaml --max-steps 2 --device cpu
```

So sánh Dense và MoE trên cùng validation split, context, batch, precision và
device; benchmark ghi loss/PPL, validation tokens/s, peak VRAM, parameter counts
và routing distribution:

```bash
python -m experiments.benchmark_moe \
  --dense-checkpoint runs/dense/best.pt \
  --moe-checkpoint runs/moe/best.pt \
  --validation-tokens artifacts/validation_tokens.pt \
  --precision fp16 --device auto --output reports/benchmark_moe.json
```

Notebook `04_moe.ipynb` huấn luyện Dense ~70.0M và MoE ~119.2M tổng/~72.0M active
trên cùng cấu hình dữ liệu và ngân sách 10k × 4 × 1024 × 2 = 81.92M token/mô hình.
Hai GPU khả dụng thì hai job chạy riêng trên GPU 0/1; nếu chỉ có một GPU, notebook
tự chạy tuần tự. Benchmark inference đo tuần tự để tránh tranh GPU.

## M2 — Dense GPT

Bắt đầu bằng tiny config trên cache M1:

```bash
python train.py --config configs/tiny.yaml --max-steps 100 --device auto
python -m src.inference.generate --checkpoint runs/tiny/best.pt \
  --tokenizer artifacts/tokenizer.json --prompt "Once upon a time"
python evaluate.py --checkpoint runs/tiny/best.pt --tokens artifacts/validation_tokens.pt

# So sánh cache/no-cache; cache dùng buffer cấp phát trước, mặc định 1 warm-up/3 lượt đo.
python -m experiments.benchmark_kv --checkpoint runs/dense/best.pt \
  --contexts 128 512 768 1536 --new-tokens 256 --warmup 1 --repeats 7 \
  --backends manual sdpa --precision fp16 --device auto
```

Benchmark M3 cuối cùng dùng checkpoint Dense M2, Tesla T4, FP16, context 128/512/768/1536 và sinh 256 token; một warm-up, bảy lượt đo, báo cáo median. Ma trận 2×2 so sánh attention Manual/SDPA và KV Cache bật/tắt; JSON/CSV ghi riêng first-token latency, TPOT, throughput, VRAM đỉnh và RoPE factor. Artifact hiện tại nằm trong `reports/benchmark_kv.*`.

Trainer ghi validation loss/perplexity, tokens/s, peak VRAM và lưu `last.pt`,
`best.pt`, `metrics.jsonl`. Resume bằng `--resume runs/tiny/last.pt`.
`--overfit-batch` kiểm tra khả năng giảm loss trên một batch cố định.
Mô hình chính dùng `configs/dense.yaml` (~70M parameters, 1024 context, 10k steps).

Trên Kaggle: commit/push M2, điền hash vào `notebooks/02_dense_gpt.ipynb`,
đính kèm M1 artifacts đã tải lên như Kaggle Dataset và đặt `M1_ARTIFACTS_INPUT`
thành thư mục input. Chọn Internet và bật GPU T4 để clone/cài dependencies và train.
Notebook chạy cấu hình Dense chính và sinh mẫu văn bản. Dùng Save Version để lưu
metrics và checkpoint trong Kaggle Output.

## M5 — Continued training ở context 2048

`configs/long_context.yaml` khởi tạo từ Dense M2 đã train, bắt đầu optimizer mới,
dùng RoPE position interpolation ×2 và sequence length 2048. Trainer hỗ trợ
`--init-from` để chỉ nạp trọng số, không nạp optimizer/scheduler cũ:

```bash
python train.py --config configs/long_context.yaml --max-steps 2000 \
  --init-from runs/dense/best.pt --device cuda
```

`notebooks/05_long_context_niah.ipynb` performs continued training and evaluates
NIAH at contexts 128/512/1024/2048 with beginning/middle/end needle positions.
The saved 0/240 score is the zero-shot baseline before task-specific NIAH
fine-tuning. Synthetic NIAH is diagnostic, not a comprehensive retrieval measure.

## M5b — Supervised fine-tuning cho NIAH

`experiments/finetune_niah.py` fine-tunes các trọng số Dense từ checkpoint M5
bằng dữ liệu key/value tổng hợp. Train, validation và benchmark dùng cùng định
dạng key `KEY-XXXXXXXX`, nhưng tạo các key rời nhau theo seed. Loss chỉ tính trên
code trả lời và EOS; prompt truy xuất không bị tính như mục tiêu ngôn ngữ.
Context huấn luyện 512/1024/2040 giữ phần trả lời trong cửa sổ 2048 token.
Mỗi lần đánh giá ngoài teacher-forced loss còn sinh tự do trên tối đa 64 mẫu
validation và ghi exact-match theo context/vị trí. `best.pt` được chọn theo
exact-match, rồi dùng validation loss để phân xử khi bằng điểm.

```bash
python -m experiments.finetune_niah \
  --checkpoint runs/long_context/best.pt \
  --tokenizer artifacts/tokenizer.json \
  --steps 1000 --device cuda

python -m experiments.benchmark_context \
  --checkpoint runs/niah_ft/best.pt --tokenizer artifacts/tokenizer.json \
  --contexts 128 512 1024 2048 --factors 2 \
  --positions 0.1 0.5 0.9 --repeats 20 \
  --output reports/benchmark_niah_after.json
```

The earlier `07_niah_finetune.ipynb` and `08_niah_sft_diagnostics.ipynb` runs
reduced validation loss but still scored 0/240 held-out exact matches. They are
retained as diagnostic stages preceding the final curriculum run in M9. Their
reports use the `benchmark_niah_sft_v2_*` names. Synthetic NIAH does not measure
general language ability.

## M6 — Weight-only and native CUDA INT8

The command below runs the weight-only PTQ reference. It stores INT8 weights,
then dequantizes them to FP32 for evaluation; its throughput is not native INT8
performance.

```bash
python -m experiments.benchmark_int8 --checkpoint runs/dense/best.pt \
  --validation-tokens artifacts/validation_tokens.pt --output reports/benchmark_int8.json
```

Notebook `06_int8.ipynb` also evaluates the final hybrid native CUDA path. It
quantizes activations dynamically per token row, stores per-output-channel INT8
Linear weights, performs `torch._int_mm` with INT32 accumulation, and converts
Linear outputs back to FP32. Forty-nine Linear layers use INT8 GEMM; other model
operations remain FP32. In the saved Tesla T4 run, unique resident model storage
falls from 280.07 MB to 90.87 MB (67.55% lower), with validation PPL changing
from 3.19587 to 3.19628 (+0.01281%). Decode throughput depends on context and
does not show a general speedup. The native path requires a compatible CUDA GPU;
CPU inference is unsupported.

The report is `reports/benchmark_int8_native_cuda.json`; the serialized model
artifact is `reports/benchmark_int8_native_cuda.zip` after downloading the Kaggle
output. Set `MINIGPT_NATIVE_INT8_CHECKPOINT` if it is stored elsewhere. The large
model artifact is excluded from Git by the checkpoint/archive ignore rules;
retain it as a Kaggle or external project artifact rather than committing it.

## M9 — Final synthetic NIAH result

`notebooks/09_niah_curriculum.ipynb` fine-tunes the Dense long-context model on
synthetic key/code retrieval examples and evaluates held-out keys. The saved
comparison in `reports/benchmark_niah_v3_comparison.json` records 239/240 exact
matches (99.58%) after curriculum fine-tuning versus 0/240 for the zero-shot
baseline. This result applies to the tested synthetic format and does not
establish general-purpose or natural-document retrieval ability. The web app's
NIAH tab runs one illustrative sample, not the 240-query benchmark.
