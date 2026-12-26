param(
    [ValidateSet("yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolo11n", "yolo11s", "yolo11m", "yolo11l")]
    [string]$Model = "yolov8s",
    [switch]$IncludeDataset
)

$ErrorActionPreference = "Stop"

New-Item -ItemType Directory -Force -Path "models" | Out-Null
New-Item -ItemType Directory -Force -Path "dataset" | Out-Null
New-Item -ItemType Directory -Force -Path "captures" | Out-Null
New-Item -ItemType Directory -Force -Path "logs" | Out-Null

$ModelUrls = @{
    "yolov8n" = "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx"
    "yolov8s" = "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8s.onnx"
    "yolov8m" = "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8m.onnx"
    "yolov8l" = "https://huggingface.co/cabelo/yolov8/resolve/main/yolov8l.onnx"
    "yolo11n" = "https://huggingface.co/unileon-robotics/YOLO11-ONNX/resolve/main/yolo11n.onnx"
    "yolo11s" = "https://huggingface.co/shadow-cann/hispark-modelzoo-yolo11s/resolve/main/yolo11s.onnx"
    "yolo11m" = "https://huggingface.co/deepghs/yolos/resolve/main/yolo11m/model.onnx"
    "yolo11l" = "https://huggingface.co/MikeLud/ObjectDetectionYOLO11-ONNX/resolve/825c176df32d880305b6acf562f7f3b2071cbc15/yolo11l.onnx"
}

$OutPath = "models\$Model.onnx"
Write-Host "Downloading $Model ONNX model -> $OutPath ..." -ForegroundColor Cyan
Invoke-WebRequest -Uri $ModelUrls[$Model] -OutFile $OutPath -UseBasicParsing
$SizeMb = [math]::Round((Get-Item $OutPath).Length / 1MB, 2)
Write-Host "Model saved: $OutPath ($SizeMb MB)" -ForegroundColor Green

if ($IncludeDataset) {
    $ZipPath = "dataset\coco128.zip"
    $CocoUrl = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
    Write-Host "Downloading COCO128 sample dataset -> $ZipPath ..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri $CocoUrl -OutFile $ZipPath -UseBasicParsing
    Write-Host "Extracting COCO128 into dataset\ ..." -ForegroundColor Cyan
    Expand-Archive -Path $ZipPath -DestinationPath "dataset" -Force
    Remove-Item $ZipPath -Force
    Write-Host "COCO128 extracted to dataset\coco128" -ForegroundColor Green
}
