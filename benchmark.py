import time
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_score, recall_score

def run_benchmark():
    # 1. Load Data
    print("Loading dataset...")
    start_load = time.time()
    df = pd.read_csv('creditcard.csv')
    load_time = time.time() - start_load
    print(f"Data loaded in {load_time:.4f} seconds. Shape: {df.shape}")

    # Chuẩn bị dữ liệu đầu vào (Features) và nhãn (Target)
    X = df.drop(columns=['Class'])
    y = df['Class']

    # Chia tập dữ liệu train/test tỷ lệ 80/20. 
    # Stratify theo y vì bộ dữ liệu credit card fraud cực kỳ mất cân bằng (imbalanced)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Chuyển đổi định dạng dữ liệu cho LightGBM
    train_data = lgb.Dataset(X_train, label=y_train)
    test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

    # 2. Cấu hình các tham số huấn luyện (Train params)
    params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'learning_rate': 0.1,
        'num_leaves': 31,
        'verbose': -1,
        'random_state': 42
    }

    print("Training LightGBM model...")
    evals_result = {}
    
    start_train = time.time()
    # Huấn luyện mô hình và sử dụng Early Stopping để tìm Best Iteration
    bst = lgb.train(
        params,
        train_data,
        num_boost_round=500,
        valid_sets=[test_data],
        callbacks=[
            lgb.early_stopping(stopping_rounds=30),
            lgb.record_evaluation(evals_result)
        ]
    )
    train_time = time.time() - start_train
    best_iter = bst.best_iteration
    print(f"Training completed in {train_time:.4f} seconds. Best iteration: {best_iter}")

    # 3. Đánh giá mô hình trên tập Test
    print("Evaluating model...")
    y_pred_prob = bst.predict(X_test, num_iteration=best_iter)
    y_pred_class = (y_pred_prob >= 0.5).astype(int)

    auc_roc = roc_auc_score(y_test, y_pred_prob)
    accuracy = accuracy_score(y_test, y_pred_class)
    f1 = f1_score(y_test, y_pred_class)
    precision = precision_score(y_test, y_pred_class)
    recall = recall_score(y_test, y_pred_class)

    # 4. Đo đạc độ trễ suy luận (Inference Latency & Throughput)
    # Đo độ trễ trung bình khi dự đoán cho 1 dòng đơn lẻ (lặp lại 1000 lần)
    single_row = X_test.iloc[[0]]
    # Warmup
    _ = bst.predict(single_row, num_iteration=best_iter)
    
    start_lat = time.time()
    num_runs = 1000
    for _ in range(num_runs):
        _ = bst.predict(single_row, num_iteration=best_iter)
    latency_1row = (time.time() - start_lat) / num_runs * 1000 # chuyển sang ms

    # Đo thông lượng khi dự đoán đồng thời 1000 dòng
    batch_rows = X_test.iloc[:1000]
    # Warmup
    _ = bst.predict(batch_rows, num_iteration=best_iter)
    
    start_tp = time.time()
    _ = bst.predict(batch_rows, num_iteration=best_iter)
    batch_time = time.time() - start_tp
    throughput_1000 = 1000 / batch_time # rows/second

    # Tổng hợp kết quả
    results = {
        "load_time_seconds": round(load_time, 4),
        "train_time_seconds": round(train_time, 4),
        "best_iteration": best_iter,
        "auc_roc": round(auc_roc, 6),
        "accuracy": round(accuracy, 6),
        "f1_score": round(f1, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "inference_latency_ms": round(latency_1row, 4),
        "inference_throughput_fps": round(throughput_1000, 2)
    }

    # Lưu kết quả ra file JSON
    with open('benchmark_result.json', 'w') as f:
        json.dump(results, f, indent=4)
    print("\nResults saved to benchmark_result.json")

    # In bảng kết quả hiển thị trên Terminal
    print("\n" + "="*55)
    print(f"{'Metric':<35} | {'Value':<15}")
    print("="*55)
    print(f"{'Thời gian load data':<35} | {results['load_time_seconds']:.4f} s")
    print(f"{'Thời gian training':<35} | {results['train_time_seconds']:.4f} s")
    print(f"{'Best iteration':<35} | {results['best_iteration']}")
    print(f"{'AUC-ROC':<35} | {results['auc_roc']:.6f}")
    print(f"{'Accuracy':<35} | {results['accuracy']:.6f}")
    print(f"{'F1-Score':<35} | {results['f1_score']:.6f}")
    print(f"{'Precision':<35} | {results['precision']:.6f}")
    print(f"{'Recall':<35} | {results['recall']:.6f}")
    print(f"{'Inference latency (1 row)':<35} | {results['inference_latency_ms']:.4f} ms")
    print(f"{'Inference throughput (1000 rows)':<35} | {results['inference_throughput_fps']:.2f} rows/s")
    print("="*55)

if __name__ == "__main__":
    run_benchmark()