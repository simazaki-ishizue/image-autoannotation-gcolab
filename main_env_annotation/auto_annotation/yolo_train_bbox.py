from ultralytics import YOLO
import os
import wandb

def main():

    # 1. 最初にモードを「無効」に設定
    os.environ["WANDB_MODE"] = "disabled"

    # load the model
    model = YOLO("/content/yolo11n.pt")

    # load the data.yaml file
    config_file_path = "/content/auto_annotation/dataset/dataset.yaml"

    # Specify the output directory for storing the result 

    project = "auto_annotation-project"
    experiment = "auto_annotation-small2"

    batch_size = -1 # Reduce it to 16 if you have memory issues 

    # Train the model

    results = model.train( data=config_file_path,
                          epochs = 100,
                          project=project ,
                          name = experiment,
                          batch = batch_size ,
                          device = 0 ,
                          patience = 40 ,
                          imgsz=640 ,
                          verbose = True,
                          val= True)
    
if __name__ == "__main__":
    main()


