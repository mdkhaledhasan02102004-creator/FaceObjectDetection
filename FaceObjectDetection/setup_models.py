import urllib.request

print("Downloading model files...")

# Prototxt
prototxt_url = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/voc/MobileNetSSD_deploy.prototxt"
urllib.request.urlretrieve(prototxt_url, "MobileNetSSD_deploy.prototxt")

# Caffemodel
caffemodel_url = "https://github.com/chuanqi305/MobileNet-SSD/releases/download/v1.0/MobileNetSSD_deploy.caffemodel"
urllib.request.urlretrieve(caffemodel_url, "MobileNetSSD_deploy.caffemodel")

print("Download complete!")