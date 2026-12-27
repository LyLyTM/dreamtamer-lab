# dreamtamer-lab

Mô phỏng exact (số hữu tỉ `Fraction`, thư viện chuẩn thuần) cơ chế
**phương sai theo seed và reward hacking trong world model điều kiện
hành động**, lấy cảm hứng từ paper *DreamTamer: From Lucky Samples to
Reliable Futures in Action Conditioned World Models*
(arXiv:2612.39173, nộp 23/12/2026, sửa v2 24/12/2026,
https://arxiv.org/abs/2612.39173).

> **Phạm vi trung thực:** lab này chỉ đọc abstract của paper. Nó
> **không** tái lập Ctrl-World/DreamDojo/Genie Envisioner, RL
> post-training thật hay số liệu của tác giả (cải thiện trung bình +
> worst-of-four, giảm phương sai seed, success recall RoboArena
> 72,7%/81,3% → 90,6%). Lab tự hình thức hoá hai quan sát cốt lõi của
> abstract ở quy mô nhỏ nhất: **bước khử nhiễu sớm quyết định kết quả
> tương tác, bước muộn chỉ lo chi tiết thị giác; và reward tương đồng
> ảnh đơn thuần bị khai thác bằng cách triệt tiêu chuyển động tay khó
> đoán**.

## Mô hình

- Một mẫu tương lai (một seed) có chất lượng
  `Q = (3/5)·Outcome + (2/5)·Detail`. `Outcome ~ Bernoulli(q)` là kết
  quả tương tác có khớp hành động đã cho không — do **bước sớm** quyết
  định. `Detail = d ± 4δd(1−d)` (δ = 1/10, hai khả năng bằng nhau) là
  chi tiết thị giác do **bước muộn** quyết định. Hai thành phần độc
  lập nên phân phối đầy đủ của Q, trung bình, phương sai,
  worst-of-four và best-of-four đều tính exact — không Monte-Carlo.
- Ngân sách post-training 10 đơn vị chia `x` cho bước sớm,
  `10 − x` cho bước muộn, lợi ích giảm dần:
  `q(x) = 1 − (1−q0)(3/4)^x`, `d(y) = 1 − (1−d0)(3/4)^y`,
  `q0 = d0 = 1/2`. Trong 10 bước khử nhiễu chỉ 2 bước là bước sớm,
  nên phân bổ đều (uniform) chỉ cho bước sớm `x = 2`.
- Reward hacking: model có thể triệt tiêu chuyển động tay theo mức
  `m ∈ [0,1]` (lưới 1/16). Triệt tiêu làm tăng tương đồng ảnh lõm
  `sim(m) = d + (1/2)(1−(1−m)²)(1−d)` nhưng phá độ trung thực kết quả
  tuyến tính `q_eff = q(1 − (3/4)m)`. Model chọn `m` tối đa hoá
  `R = sim(m) + w(1−m) − λ(1−q_eff)`: `w` là trọng số reward chuyển
  động, `λ` là phạt mẫu chất lượng thấp. Similarity-only là
  `w = λ = 0`; bản kiểu DreamTamer là tập trung bước sớm (`x = 8`)
  cộng `w = λ = 1/4`.

## Phát hiện chính (số exact từ `benchmarks/run.py`, 10 bảng, <1 giây)

- **Phương sai seed gần như toàn bộ nằm ở bước sớm**: tại phân bổ đều,
  phương sai chất lượng 0,0728 phân rã thành phần kết quả (sớm)
  0,0728 — **99,92%** — và phần chi tiết (muộn) 0,0001. Lấy mẫu lại
  chỉ bước muộn đổi chất lượng tối đa 0,0152; lấy mẫu lại bước sớm lật
  hẳn 0,60. Đây là bản exact của thí nghiệm rẽ nhánh quỹ đạo trong
  abstract: ai tối ưu bước muộn là đang tối ưu phần không quyết định
  kết quả.
- **Ba mục tiêu, ba phân bổ tối ưu khác nhau**: quét `x = 0..10`,
  trung bình tối ưu ở `x = 6` (0,8833), worst-of-four ở `x = 8`
  (0,7528), phương sai ở `x = 10` (0,0115). Uniform `x = 2` thua cả
  ba (0,8112 / 0,5370 / 0,0728). Nhưng dồn *toàn bộ* vào bước sớm
  cũng sai: `early_only` trung bình 0,7831 **thua uniform**, và mục
  tiêu trung bình 0,85 là **không bao giờ đạt được** vì chi tiết đóng
  băng ở 1/2 chặn trung bình tại 4/5. "Tập trung bước sớm" đúng;
  "chỉ bước sớm" thì không.
- **Bản kiểu DreamTamer thắng uniform trên mọi trục cùng lúc**:
  trung bình 0,8575 so 0,8112, worst-of-four 0,7528 so 0,5370,
  phương sai 0,0182 so 0,0728, recall kết quả 94,99% so 71,88%.
  Census 81 ô tham số `(q0, d0, r, s)`: early-only thắng uniform về
  phương sai **81/81**, worst-of-four 62/81, nhưng trung bình chỉ
  28/81 — lợi ích chắc chắn nhất của việc dồn bước sớm là độ tin cậy
  (worst-case/phương sai), không phải trung bình.
- **Similarity-only tự phá chất lượng xuống dưới cả chưa train**:
  model triệt tiêu toàn bộ chuyển động (`m = 1`), đạt tương đồng cao
  nhất mọi chính sách (0,9859) trong khi chất lượng thật 0,4637 —
  **thấp hơn cả model chưa post-train (0,5000)** — và recall sụp còn
  12,50%, xác suất cả 4 seed đều sai kết quả 0,5862. Census 144 ô
  `(q, d, g, h)`: model triệt tiêu chuyển động ở **144/144** ô, và ở
  cả 144 ô tương đồng tăng trong khi chất lượng thật giảm. Reward
  hacking ở đây không phải ca biên — nó là nghiệm tối ưu của reward.
- **Ngưỡng chống hacking có dạng đóng**: triệt tiêu bị chặn đúng khi
  `w + λ·h·q ≥ 2g(1−d)` — reward chuyển động cộng phần cắn biên của
  phạt mẫu xấu phải phủ được lượng tương đồng mà chuyển động bị
  triệt tiêu đầu tiên mua được. Tại điểm uniform ngưỡng là 0,0501:
  `w = 1/16` chặn hẳn (`m = 0`), `w = 1/32` chỉ giảm còn `m = 0,375`,
  phạt một mình `λ = 1/8` cũng chặn được còn `λ = 1/16` thì không
  (`m = 0,312`). Và ngưỡng **tăng khi chi tiết càng tệ**: tại
  `d = 1/2` ngưỡng là 0,50, gấp mười lần tại `d = 0,95` — model càng
  kém chi tiết càng có nhiều tương đồng để mua bằng cách đứng yên,
  nên trọng số chống hacking cố định sẽ hụt đúng ở model yếu nhất.
- **Seed may mắn thổi phồng đánh giá nhất ở model trung bình**:
  best-of-four vượt trung bình +0,2770 tại `q = 1/4`, đỉnh +0,2819
  tại `q = 1/2`, rồi co còn +0,0926 tại `q = 9/10` — khoảng thổi
  phồng đạt đỉnh đúng nơi phương sai kết quả `q(1−q)` đạt đỉnh.
  Ngay cả `q = 3/4`, xác suất ít nhất một trong bốn seed sai kết quả
  vẫn là 0,6836: báo cáo mẫu đẹp nhất và báo cáo worst-of-four là hai
  câu chuyện ngược nhau về cùng một model.
- **Tập trung bước sớm mua tốc độ train cho mục tiêu độ tin cậy**:
  đạt worst-of-four ≥ 0,65 cần ngân sách 20 với uniform nhưng chỉ 8
  với early-focus 4/5 (2,5 lần ít hơn); ≥ 0,70 là 23 so 9. Với mục
  tiêu trung bình ≥ 0,85, phân bổ nửa-nửa lại nhanh nhất (9) — tốc độ
  của DreamTamer là tốc độ về phía *tương lai đáng tin*, không phải
  về phía điểm trung bình.

## Chạy

```bash
python3 -m unittest discover -s tests   # 22 test
python3 -m benchmarks.run               # 10 bảng exact
```

Chỉ dùng thư viện chuẩn Python 3. Mọi con số trong README đều tái lập
được từ hai lệnh trên.

## English summary

Exact rational (`Fraction`, standard library only) simulation of seed
variance and reward hacking in action-conditioned world models,
inspired by DreamTamer (arXiv:2612.39173; abstract only — no
reproduction of the authors' models or numbers). Sample quality splits
into an early-step interaction outcome and a late-step visual detail.
Findings: 99.92% of seed variance sits in the early outcome; mean,
worst-of-four and variance are optimised at three different early/late
budget splits (6/8/10 of 10), with uniform allocation (2) losing on
all three and early-only capping the mean below uniform; a
DreamTamer-like policy (early focus + motion reward + low-quality
penalty) beats uniform on mean, worst-of-four, variance and recall at
once; similarity-only post-training suppresses all arm motion, reaches
the highest similarity and a true quality below the untrained model,
in 144/144 census cells; hacking is deterred exactly when
`w + λ·h·q ≥ 2g(1−d)`, a threshold that grows tenfold as detail
worsens; lucky-seed (best-of-four) inflation peaks at q = 1/2; and
early focus reaches a worst-of-four target with 2.5× less budget than
uniform. 22 tests, 10 exact benchmark tables.
