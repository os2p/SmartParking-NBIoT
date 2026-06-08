$env:CLOUD_SDK_AK="HPUACAI52AFH8YXNZISC"
$env:CLOUD_SDK_SK="d9dJCeKz4fyvYlYoMKB7TalIDs4t1Y2nRoAJvzUl"
$env:HUAWEI_PROJECT_ID="019dd78093cc7fc2b0174a7497850d77"
$env:HUAWEI_IOTDA_ENDPOINT="https://78ce30ff61.st1.iotda-app.cn-north-4.myhuaweicloud.com"
$env:HUAWEI_DEVICE_ID="69f197f4cbb0cf6bb955e421_863335072062306"
python -m uvicorn web_app:app --host 127.0.0.1 --port 8000