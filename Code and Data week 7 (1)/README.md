# UET.AI2010 - tuan7 (Thực hành tài liệu tuần 7)

- **Người thực hiện:** Doãn Hồng Nam
- **Cấu trúc thư mục:**
  - `code/`: chứa 15 file thực hành từ `01_linreg.py` đến `15_iris_demo.py`
  - `data/`: chứa các tập dữ liệu CSV (`diem_thi.csv`, `khach_hang.csv`, `iris.csv`)
  - `gen_data.py`: script tạo lại dữ liệu mẫu với seed cố định
  - `UET_AI3_tuan7_Notebook.ipynb`: file Jupyter Notebook lưu mã nguồn và kết quả chạy thực tế
  - `README.md`, `README.txt`: báo cáo kết quả thực hành và hướng dẫn chạy
- **Lệnh cài thư viện:**

```bash
python -m pip install numpy pandas scikit-learn matplotlib
```

## Kết quả chạy thực tế

### 01_linreg.py — Hồi quy tuyến tính

- Lệnh chạy: `python code/01_linreg.py`
- Output console thực tế:

```text
He so: [ 0.88 -0.27] Chan: 1.6
RMSE: 0.71 | R2: 0.897
Du doan diem: [6.6]
```

- Ghi chú: Mô hình học được hệ số `0.88` cho `gio_hoc`, `-0.27` cho `so_buoi_vang` và hệ số chặn `1.6`, cho thấy học nhiều giúp tăng điểm còn nghỉ nhiều làm giảm điểm. Trên tập test, mô hình đạt `RMSE = 0.71`, `R2 = 0.897` và dự đoán sinh viên học 6 giờ, vắng 1 buổi đạt `6.6` điểm.

### 02_gradient_descent.py — Hạ gradient cho hồi quy tuyến tính

- Lệnh chạy: `python code/02_gradient_descent.py`
- Output console thực tế:

```text
epoch 0 MSE = 30.053
epoch 500 MSE = 0.654
epoch 1000 MSE = 0.652
epoch 1500 MSE = 0.652
w = 0.873  b = 0.915
```

- Ghi chú: Hàm mất mát `MSE` giảm nhanh từ `30.053` ở epoch 0 xuống `0.654` ở epoch 500 rồi hội tụ ổn định quanh `0.652` từ epoch 1000. Sau 2000 vòng lặp với `lr = 0.01`, tham số tìm được là `w = 0.873` và `b = 0.915`.

### 03_logistic.py — Hồi quy Logistic

- Lệnh chạy: `python code/03_logistic.py`
- Output console thực tế:

```text
Accuracy: 0.867
1 gio hoc -> P(dau) = 0.004
2 gio hoc -> P(dau) = 0.023
3 gio hoc -> P(dau) = 0.131
4 gio hoc -> P(dau) = 0.492
6 gio hoc -> P(dau) = 0.976
```

- Ghi chú: Mô hình đạt độ chính xác `0.867` trên tập test phân loại đậu/rớt theo `gio_hoc`, với xác suất đậu tăng dần từ `0.004` (1 giờ) lên `0.492` (4 giờ) và `0.976` (6 giờ). Khi chạy có xuất hiện cảnh báo `OptimizeWarning: Unknown solver options: iprint` từ scikit-learn nhưng không ảnh hưởng kết quả.

### 04_knn_scratch.py — Thuật toán k-NN tự cài đặt

- Lệnh chạy: `python code/04_knn_scratch.py`
- Output console thực tế:

```text
Accuracy (k=5): 0.978
```

- Ghi chú: Cài đặt k-NN bằng khoảng cách Euclid với `k = 5` trên `data/iris.csv` (chia 70/30) đạt độ chính xác `0.978`. Độ chính xác cao ngay cả khi chưa chuẩn hóa do các đặc trưng kích thước cánh hoa phân tách tốt 3 loài.

### 05_tree.py — Cây quyết định

- Lệnh chạy: `python code/05_tree.py`
- Output console thực tế:

```text
Accuracy: 0.933
|--- rong_canh <= 0.70
|   |--- class: 0
|--- rong_canh >  0.70
|   |--- rong_canh <= 1.55
|   |   |--- dai_canh <= 4.95
|   |   |   |--- class: 1
|   |   |--- dai_canh >  4.95
|   |   |   |--- class: 2
|   |--- rong_canh >  1.55
|   |   |--- dai_canh <= 4.85
|   |   |   |--- class: 1
|   |   |--- dai_canh >  4.85
|   |   |   |--- class: 2
```

- Ghi chú: Cây quyết định với `max_depth = 3` đạt độ chính xác `0.933` trên tập test Iris. Các luật `NẾU–THÌ` in ra tách chủ yếu theo `rong_canh` (ngưỡng `0.70`, `1.55`) và `dai_canh` (`4.95`, `4.85`) nên khá dễ đọc và giải thích.

### 06_kmeans_scratch.py — Phân cụm K-Means tự cài đặt

- Lệnh chạy: `python code/06_kmeans_scratch.py`
- Output console thực tế:

```text
So vong lap: 8
Tam cum (thu nhap, diem chi tieu):
 [[29.  73.5]
 [60.3 49. ]
 [88.3 24.9]]
Kich thuoc cum: [50 60 40]
```

- Ghi chú: Thuật toán K-Means với `k = 3` hội tụ sau `8` vòng lặp trên tập dữ liệu khách hàng. Ba cụm tạo thành có kích thước `[50, 60, 40]` với tọa độ tâm nằm quanh `(29.0, 73.5)`, `(60.3, 49.0)` và `(88.3, 24.9)`.

### 07_qlearning.py — Học tăng cường Q-Learning

- Lệnh chạy: `python code/07_qlearning.py`
- Output console thực tế:

```text
v v > v
v v X v
v v v v
> > > G
```

- Ghi chú: Sau 2000 tập học trên lưới `4x4` (`alpha = 0.5, gamma = 0.9, eps = 0.2`), tác nhân tìm được đường đi tối ưu từ `(0, 0)` đến đích `G` tại `(3, 3)`. Các mũi tên xung quanh ô `(1, 2)` đều tránh được ô bẫy `X`.

### 08_perceptron.py — Perceptron đơn tầng

- Lệnh chạy: `python code/08_perceptron.py`
- Output console thực tế:

```text
AND: w=[0.2 0.1], b=-0.2, accuracy=1.00
OR: w=[0.1 0.1], b=0.0, accuracy=1.00
XOR: w=[-0.1  0. ], b=0.1, accuracy=0.50
```

- Ghi chú: Perceptron đơn tầng đạt độ chính xác `1.00` với hai bài toán tách tuyến tính `AND` và `OR`, nhưng chỉ đạt `0.50` với `XOR`. Kết quả cho thấy một siêu phẳng tuyến tính đơn lẻ không giải được dữ liệu phi tuyến như `XOR`.

### 09_forward_backward.py — Lan truyền tới và lan truyền ngược

- Lệnh chạy: `python code/09_forward_backward.py`
- Output console thực tế:

```text
h = [0.646 0.668]  p = 0.542  L = 0.21
dL/dW2 = [-0.147 -0.152]
dL/dW1 =
 [[-0.036  0.025]
 [-0.     0.   ]]
```

- Ghi chú: Đoạn code tính một bước lan truyền tới và ngược cho mẫu `x = [1.0, 0.0]`, thu được `h = [0.646, 0.668]`, đầu ra `p = 0.542` và mất mát `L = 0.21`. Do thành phần thứ hai của `x` bằng `0` nên hàng thứ hai của `dL/dW1` cũng bằng `0`.

### 10_mlp_scratch.py — Mạng MLP tự cài đặt giải XOR

- Lệnh chạy: `python code/10_mlp_scratch.py`
- Output console thực tế:

```text
0 loss = 0.2749
1000 loss = 0.0135
2000 loss = 0.0023
3000 loss = 0.0012
4000 loss = 0.0008
5000 loss = 0.0006
Du doan: [0.02 0.98 0.98 0.03]
```

- Ghi chú: Thêm một tầng ẩn gồm 4 nơ-ron (`2 -> 4 -> 1`, `lr = 1.0`) giúp hàm mất mát giảm từ `0.2749` xuống `0.0006` sau 5000 epoch. Dự đoán cuối `[0.02, 0.98, 0.98, 0.03]` khớp sát với nhãn `XOR` `[0, 1, 1, 0]`.

### 11_moons.py — So sánh 4 mô hình trên dữ liệu make_moons

- Lệnh chạy: `python code/11_moons.py`
- Output console thực tế:

```text
Logistic       train=0.854  test=0.908
k-NN (k=5)     train=0.929  test=0.950
Cay (depth=4)  train=0.904  test=0.908
MLP (16,16)    train=0.925  test=0.942
```

- Ghi chú: Trên dữ liệu hai nửa vầng trăng có nhiễu, `k-NN (k=5)` đạt `0.950` và `MLP (16,16)` đạt `0.942` trên tập test, cao hơn `Logistic` (`0.908`) và `Cay (depth=4)` (`0.908`). Điều này cho thấy k-NN và MLP xử lý biên phân lớp cong tốt hơn; cảnh báo `OptimizeWarning` từ `LogisticRegression` không ảnh hưởng kết quả.

### 12_digits.py — Nhận dạng chữ số viết tay bằng MLP

- Lệnh chạy: `python code/12_digits.py`
- Output console thực tế:

```text
So mau: 1797 | dac trung: 64 | lop: 10
Train acc: 1.0
Test  acc: 0.976
```

- Ghi chú: Mạng `MLPClassifier((64, 32))` huấn luyện trên `1797` mẫu ảnh chữ số `8x8` (64 đặc trưng đã chuẩn hóa về `[0, 1]`, 10 lớp) đạt `1.0` trên tập train và `0.976` trên tập test. Mô hình nhận dạng tốt phần lớn các chữ số viết tay kích thước nhỏ.

### 13_conv.py — Phép tích chập 2D với bộ lọc Sobel

- Lệnh chạy: `python code/13_conv.py`
- Output console thực tế:

```text
Kich thuoc anh: (8, 8) -> ban do dac trung: (6, 6)
[[-34 -22 -22  31  56   9]
 [-17 -35 -35  42  52   5]
 [ -5 -42 -42  30  46  14]
 [ -2 -17 -34 -18  26  35]
 [ -8  -5 -11 -41  -7  46]
 [-23 -21  -1 -26  -2  47]]
```

- Ghi chú: Bộ lọc Sobel nét dọc `3x3` trượt qua ảnh `8x8` (không padding, stride 1) tạo ra bản đồ đặc trưng kích thước `(6, 6)`. Các cột có giá trị dương/âm lớn trong ma trận đầu ra thể hiện vị trí các biên dọc rõ trên ảnh.

### 14_regularization.py — Điều chuẩn trên MLP

- Lệnh chạy: `python code/14_regularization.py`
- Output console thực tế:

```text
Khong dieu chuan         train=0.906  test=0.850
Weight decay (alpha=1)   train=0.883  test=0.858
Early stopping           train=0.778  test=0.800
```

- Ghi chú: Trên dữ liệu `make_moons` nhiều nhiễu (`noise=0.35`), `Weight decay (alpha=1)` thu hẹp khoảng cách train–test từ `0.906 / 0.850` xuống `0.883 / 0.858` và cải thiện nhẹ kết quả test. Trong khi đó `Early stopping` dừng sớm trên tập nhỏ nên cả train (`0.778`) và test (`0.800`) đều giảm.

### 15_iris_demo.py — So sánh k-NN và MLP trên tập Iris

- Lệnh chạy: `python code/15_iris_demo.py`
- Output console thực tế:

```text
So mau train: 105 | So mau test: 45
Nhan lop: {0: 'setosa', 1: 'versicolor', 2: 'virginica'}

=== k-NN (k=5) ===
Train accuracy: 0.9810 | Test accuracy: 0.9111
Confusion matrix (test):
[[15  0  0]
 [ 0 15  0]
 [ 0  4 11]]

=== MLP (16, 8) ===
Train accuracy: 0.9905 | Test accuracy: 0.9556
Confusion matrix (test):
[[15  0  0]
 [ 0 15  0]
 [ 0  2 13]]
```

- Ghi chú: Cả hai mô hình kết hợp `StandardScaler` đều phân loại đúng hoàn toàn lớp `setosa` (15/15) và `versicolor` (15/15), chỉ nhầm một ít mẫu `virginica` sang `versicolor`. Trên tập test 45 mẫu, `MLP (16, 8)` đạt độ chính xác `0.9556` (43/45), cao hơn `k-NN (k=5)` đạt `0.9111` (41/45).

## Tổng kết môi trường chạy

Toàn bộ 15 file trong thư mục `code/` (`01_linreg.py` đến `15_iris_demo.py`) đã được chạy kiểm tra trực tiếp từ thư mục gốc trên Windows với Python 3.12.10 (`numpy 2.5.4`, `pandas 3.1.1`, `scikit-learn 1.5.2`, `matplotlib 3.11.2`, đặt `MPLBACKEND=Agg`). Tất cả script đều chạy xong bình thường với `exit code = 0` và đã được tổng hợp đầy đủ kết quả vào cả báo cáo này lẫn `UET_AI3_tuan7_Notebook.ipynb`.
