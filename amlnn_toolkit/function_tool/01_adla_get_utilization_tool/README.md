# 1.使用方法

## 1.1 板子连接adb, 插上网线
## 1.2 打开Powershell窗口执行 adb root & adb shell & ifconfig(获取ip)
## 1.3 PC服务器端执行
工具会自动检查 `adb devices`，并对选中的设备执行 `adb root`。
如果同时连接了多台设备，需要指定监测哪一台。

1) 使用方式一(Linux):
adb connect 10.18.9.126 (ip)
python3 NPU_utilization.py
# 多设备时：
python3 NPU_utilization.py -s 10.18.9.126:5555

2) 使用方式二(winndows):
python NPU_utilization.py
# 多设备时：
python NPU_utilization.py -s 10.18.9.126:5555

# 2.显示信息如下

![alt text](npu_utilization_detail.png)

