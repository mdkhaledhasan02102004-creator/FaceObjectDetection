$ErrorActionPreference = 'Stop'

Write-Host 'Downloading MobileNetSSD model files...'

$prototxtUrl = 'https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/voc/MobileNetSSD_deploy.prototxt'
$caffemodelUrl = 'https://github.com/PINTO0309/MobileNet-SSD-RealSense/raw/refs/heads/master/caffemodel/MobileNetSSD/MobileNetSSD_deploy.caffemodel'

Invoke-WebRequest -Uri $prototxtUrl -OutFile 'MobileNetSSD_deploy.prototxt'
Invoke-WebRequest -Uri $caffemodelUrl -OutFile 'MobileNetSSD_deploy.caffemodel'

Write-Host 'Done. Files saved in:' (Get-Location)
