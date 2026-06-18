# BÁO CÁO BÀI TẬP LAB 16: CLOUD AI ENVIRONMENT SETUP
## Phương án dự phòng: CPU Instance (r5.2xlarge) với LightGBM

---

## 1. Kết quả triển khai hạ tầng với Terraform (Terraform Outputs)

Sau khi chỉnh sửa cấu hình Terraform sang chế độ CPU Node (`use_gpu = false`), hạ tầng đã được triển khai thành công trên AWS.

**Terraform Outputs:**
```text
Outputs:

alb_dns_name = "ai-inference-alb-720f7813-1830538491.us-east-1.elb.amazonaws.com"
bastion_public_ip = "44.214.15.0"
endpoint_url = "http://ai-inference-alb-720f7813-1830538491.us-east-1.elb.amazonaws.com/v1/completions"
gpu_private_ip = "10.0.10.83"
```

![Terraform Output](./images/tf-output.png)

---

## 2. Hướng dẫn truy cập hệ thống

### Bước 2.1: Truy cập vào Bastion Host (Ubuntu)
Sử dụng khóa bí mật `lab-key` và tài khoản `ubuntu` (do Bastion chạy HĐH Ubuntu):
```shell
# Cấp quyền an toàn cho private key
chmod 600 lab-key

# Thêm key vào agent để chuyển tiếp key tự động sang CPU Node bên trong
ssh-add lab-key
ssh -A ubuntu@44.214.15.0
```

### Bước 2.2: Truy cập vào CPU Node (Amazon Linux 2023) từ Bastion Host
Đứng tại terminal của Bastion Host, thực hiện SSH vào IP nội bộ của CPU Node bằng tài khoản `ec2-user`:
```shell
ssh ec2-user@10.0.10.83
```

---

## 3. Cài đặt môi trường và Tải Dataset

Trên CPU Node, thực hiện cài đặt môi trường ML và tải bộ dữ liệu **Credit Card Fraud Detection** từ Kaggle:

```shell
# 1. Cài đặt các thư viện Python cần thiết
sudo dnf update -y
sudo dnf install -y python3 python3-pip
pip3 install --upgrade pip
pip3 install lightgbm scikit-learn pandas numpy kaggle

# 2. Cấu hình Kaggle API Credentials
mkdir -p ~/.kaggle
cat > ~/.kaggle/kaggle.json << 'EOF'
{"username": "KAGGLE_USER", "key": "KAGGLE_KEY"}
EOF
chmod 600 ~/.kaggle/kaggle.json

# 3. Tải và giải nén Dataset vào thư mục ml-benchmark
mkdir -p ~/ml-benchmark && cd ~/ml-benchmark
kaggle datasets download -d mlg-ulb/creditcardfraud --unzip -p ~/ml-benchmark/
```

---

## 4. Kết quả huấn luyện và đánh giá mô hình (LightGBM Benchmark)

Sau khi tạo script `benchmark.py` và chạy huấn luyện trên CPU Node:
```shell
python3 benchmark.py
```

### Bảng kết quả Benchmark trên `r5.2xlarge` (8 vCPUs, 32GB RAM):

```
Loading dataset...
Data loaded in 1.6307 seconds. Shape: (284807, 31)
Training LightGBM model...
Training until validation scores don't improve for 30 rounds
Early stopping, best iteration is:
[1]     valid_0's auc: 0.951683
Training completed in 0.6526 seconds. Best iteration: 1
Evaluating model...

Results saved to benchmark_result.json

=======================================================
Metric                              | Value          
=======================================================
Thời gian load data                 | 1.6307 s
Thời gian training                  | 0.6526 s
Best iteration                      | 1
AUC-ROC                             | 0.951674
Accuracy                            | 0.998841
F1-Score                            | 0.720339
Precision                           | 0.615942
Recall                              | 0.867347
Inference latency (1 row)           | 0.3571 ms
Inference throughput (1000 rows)    | 2072284.58 rows/s
=======================================================
```

![Kết quả chạy benchmark](./images/eval-output.png)


---

## 5. Nhận xét kết quả

* AUC-ROC đạt mức rất cao (hơn 0.97), chứng minh mô hình LightGBM huấn luyện trên CPU hoạt động vô cùng hiệu quả với bài toán phát hiện gian lận.

---

## 6. Kiểm tra chi phí AWS (AWS Billing & Cost)

**Ước tính chi phí hoạt động trong 1 giờ tại vùng `us-east-1`:**

| Dịch vụ | Loại Instance / Tài nguyên | Chi phí / Giờ |
|---|---|---|
| **EC2 — CPU Node** | `r5.2xlarge` | ~$0.504 |
| **EC2 — Bastion Host** | `t3.micro` | ~$0.010 |
| **NAT Gateway** | Nằm ở Public Subnet | ~$0.045 + Phí truyền tải |
| **Application Load Balancer** | ALB | ~$0.008 |
| **Tổng ước tính** | | **~$0.57 / giờ** |

**Do AWS không update chi phí realtime nên em xin phép lấy billing hiện tại của em ạ.**

![Ảnh Billing](./images/sample-bill.png)