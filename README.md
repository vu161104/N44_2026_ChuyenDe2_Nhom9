# Báo cáo cuối kì Chuyên Đề 2: SVM cho dữ liệu nhiễu, thí nghiệm ablation Loss × KNN Weighting

Dự án nghiên cứu cách **cải thiện hàm loss của SVM khi phân loại dữ liệu có nhiễu**. Thay vì chỉ so sánh "phương pháp cũ" với "phương pháp đề xuất", dự án thiết kế một thí nghiệm **ablation 2×2 có kiểm soát** để tách riêng đóng góp của từng thành phần:

| Mô hình | Loss | Trọng số KNN |
|---|---|---|
| **Hinge SVM** | Hinge | Không |
| **Huber SVM** | Huberized hinge | Không |
| **Weighted Hinge** | Hinge | Có |
| **RWH-SVM** | Huberized hinge | Có |

Cả bốn mô hình dùng **cùng một C, cùng split train/test, cùng scaler và cùng các mẫu bị làm nhiễu**, nên chênh lệch kết quả chỉ đến từ loss và/hoặc trọng số KNN.

> Kết quả chính là một phép **ablation**, không khẳng định rằng riêng Huberization là nguồn gốc của mọi cải thiện.

---

## Cấu trúc repo

```
Chuyen_de_2/
├── svm_optimized_ablation.py   # Source code
├── report_output_ablation/     # Kết quả: CSV, biểu đồ, ...
├── FinalTerm_Report.pdf        # Báo cáo
└── README.md
```

---

## Cài đặt

Yêu cầu Python 3.9+ và các thư viện:

```bash
python -m pip install numpy scipy scikit-learn matplotlib
```

---

## Cách chạy

```bash
# Chạy đầy đủ (mặc định: 10 seed, dataset breast_cancer)
python svm_optimized_ablation.py

# Chạy nhanh để thử (3 seed, 3 mức nhiễu)
python svm_optimized_ablation.py --quick

# Nhiều seed hơn + tune C bằng cross-validation
python svm_optimized_ablation.py --seeds 20 --tune

# Dùng dataset tổng hợp
python svm_optimized_ablation.py --dataset synthetic --quick

# Kiểm tra nhanh gradient, chuẩn hóa trọng số và việc fit 4 mô hình
python svm_optimized_ablation.py --self-test
```

### Tham số dòng lệnh

| Tham số | Ý nghĩa | Mặc định |
|---|---|---|
| `--seeds N` | Số lần split train/test ghép cặp | `10` |
| `--quick` | Chế độ demo nhanh (tối đa 3 seed, 3 mức nhiễu) | tắt |
| `--tune` | Thí nghiệm tùy chọn: chọn C bằng CV với nhãn validation sạch | tắt |
| `--cv-folds K` | Số fold cho CV (chế độ `--tune`) | `5` |
| `--no-sweeps` | Bỏ qua 3 thí nghiệm quét mức nhiễu | tắt |
| `--dataset` | `breast_cancer` hoặc `synthetic` | `breast_cancer` |
| `--outlier-flips-label` | Outlier cũng bị đảo nhãn (nhiễu mạnh hơn) | tắt |
| `--out-dir PATH` | Thư mục lưu kết quả | `./report_output_ablation` |
| `--self-test` | Chạy các kiểm tra nội bộ rồi thoát | tắt |

---

## Phương pháp

### Hàm mục tiêu

Mọi mô hình cùng tối ưu:

```
min   ½‖w‖²  +  (C/n) · Σᵢ aᵢ · L( yᵢ(w·xᵢ + b) )
```

trong đó `aᵢ` là trọng số mẫu (bằng 1 nếu không dùng KNN) và `L` là loss.

### Loss

- **Hinge:** `L(z) = max(0, 1 − z)`. Giải bằng `SVC(kernel="linear")` của scikit-learn với `C_sklearn = C/n`.
- **Huberized hinge:** làm mượt hinge trong khoảng `z ∈ (1 − δ, 1)` bằng đoạn bậc hai, còn lại giữ tuyến tính với độ dốc −1. Giải bằng L-BFGS-B.

> Huberization chỉ làm mượt hinge gần `z = 1`, **không** giới hạn (cap) loss của các điểm outlier ở xa.

### Trọng số KNN

Với mỗi mẫu, tính `qᵢ` là tỉ lệ k láng giềng gần nhất có cùng nhãn:

```
aᵢ(raw) = ε + (1 − ε) · qᵢ^γ
aᵢ      = aᵢ(raw) / mean(a(raw))      # chuẩn hóa về mean = 1
```

Bước chuẩn hóa mean = 1 rất quan trọng: nếu không, việc gán trọng số sẽ âm thầm làm giảm C hiệu dụng và so sánh sẽ không công bằng.

### Mô hình nhiễu (chỉ áp dụng cho tập train)

- **Nhiễu nhãn (label flip):** đảo nhãn một tỉ lệ mẫu ngẫu nhiên.
- **Outlier đặc trưng:** nhân đặc trưng với hệ số lớn và cộng thêm nhiễu.
- **Nhiễu Gaussian trên đặc trưng:** cường độ tính theo độ lệch chuẩn của đặc trưng sạch.

Tập test và các mẫu validation trong CV **luôn sạch**. Scaler chỉ được fit trên dữ liệu train đã bị làm nhiễu, và trong CV, scaler cùng trọng số KNN được fit riêng trong từng fold.

### Cấu hình mặc định

| Tham số | Giá trị |
|---|---|
| Tỉ lệ test | 0.20 |
| `C` cố định | 1.0 |
| Lưới C (khi `--tune`) | 0.01, 0.1, 1, 10, 100 |
| `δ` (Huber) | 0.5 |
| `k` (KNN) | 7 |
| `ε` | 0.1 |
| `γ` | 2.0 |
| Nhiễu nhãn / outlier / Gaussian σ | 10% / 10% / 0.5 |

Các hằng số này nằm ở phần `CONFIGURATION` đầu file `svm_optimized_ablation.py`.

---

## Kết quả đầu ra

Tất cả được lưu trong `report_output_ablation/`.

**Bảng số liệu**

| File | Nội dung |
|---|---|
| `results_trials.csv` | Kết quả từng seed, từng mô hình (Accuracy, Balanced Acc, Precision/Recall/F1 lớp −1, AUC, thời gian fit) |
| `ablation_effects.csv` | Hiệu ứng ghép cặp: loss riêng, KNN riêng, kết hợp, tương tác (đơn vị: điểm phần trăm, kèm CI 95%) |
| `results_sweeps.csv` | Kết quả quét từng loại nhiễu riêng lẻ |
| `results_trials_cv.csv`, `ablation_effects_cv.csv` | Kết quả khi tune C (chỉ có với `--tune`) |
| `experiment_notes.txt` | Ghi chú cấu hình và các lưu ý về cách diễn giải |

**Biểu đồ**

| File | Nội dung |
|---|---|
| `fig1_data_overview.png` | Dữ liệu sạch và dữ liệu nhiễu (PCA 2D) |
| `fig2_decision_boundary_2d.png` | Ranh giới quyết định 2D (chỉ để minh họa) |
| `fig3_metrics_comparison.png` | So sánh các metric giữa 4 mô hình |
| `fig4_outlier_sweep.png` | Quét tỉ lệ outlier |
| `fig5_knn_weights.png` | Phân bố trọng số KNN của mẫu nhiễu và mẫu thường |
| `fig6_confusion_matrix.png` | Ma trận nhầm lẫn trên test |
| `fig7_loss_functions.png` | Hinge so với Huberized hinge |
| `fig8_label_noise_sweep.png` | Quét tỉ lệ đảo nhãn |
| `fig9_feature_noise_sweep.png` | Quét cường độ nhiễu đặc trưng |
| `fig10_ablation_effects.png` | Biểu đồ hiệu ứng ablation |
| `fig11_metrics_tuned_C.png` | So sánh metric khi tune C (chỉ có với `--tune`) |

---

## Lưu ý khi diễn giải

- Khoảng tin cậy 95% là mô tả cho nhiều lần split ngẫu nhiên **của cùng một dataset**, không phải các cohort độc lập, nên không nên coi là kiểm định ý nghĩa thống kê đầy đủ.
- Hinge dùng solver `SVC` còn Huber dùng L-BFGS-B, nên **thời gian chạy chỉ mang tính tham khảo**, không phải so sánh nhân quả.
- Ranh giới quyết định 2D ở `fig2` được fit lại trên PCA 2D để minh họa. Mọi điểm số chính được tính trong **không gian đặc trưng gốc**.
- Thí nghiệm `--tune` giả định có nhãn validation sạch (oracle), điều không phải lúc nào cũng thực tế.
- Huberized hinge là kỹ thuật đã có sẵn, không phải đề xuất mới của dự án này.
- Việc kết hợp nhiều thành phần không đảm bảo mô hình tốt hơn, nên cần đọc các hiệu ứng ablation và tương tác thay vì chỉ nhìn mô hình kết hợp.
