import os
from ultralytics import YOLO

def main():
    # 1. FiftyOneで出力した dataset.yaml の絶対パスを取得
    # ※保存した場所に合わせてパスを調整してください
    dataset_yaml_path = os.path.abspath("./yolov11_pose_dataset/dataset.yaml")
    
    # 2. YOLOv11のモデルを初期化
    # 目的（タスク）に合わせてモデルサイズを選んでください。
    # 例: yolo11n (最軽量・高速), yolo11s (軽量), yolo11m (中型), yolo11l (大型), yolo11x (高精度)
    model = YOLO("yolo11n-pose.pt")  # 初回実行時に自動で公式の事前学習済み重みがダウンロードされます

    # 3. 学習（Training）の実行
    print(f"YOLOv11の学習を開始します。設定ファイル: {dataset_yaml_path}")
    results = model.train(
        data=dataset_yaml_path,  # dataset.yamlへのパス
        epochs=100,              # エポック数（データ量やタスクに合わせて調整）
        imgsz=640,               # 入力画像サイズ（デフォルトは640）
        batch=16,                # バッチサイズ（GPUのVRAM容量に合わせて調整。-1にすると自動調整）
        device=0,                # 使用するデバイス（GPUなら 0, 1...、CPUなら "cpu"）
        workers=8,               # データ読み込みのサブプロセス数
        project="cvat_yolo11",   # 結果を保存するプロジェクトフォルダ名
        name="experiment_1",     # 実験ごとの保存サブフォルダ名
    )
    
    print("学習が完了しました！")
    print(f"最高精度の重み（ベストモデル）は以下に保存されています:\n{results.save_dir}/weights/best.pt")

if __name__ == "__main__":
    main()
    
