import subprocess
import json
def scan_nvme():
    nvme_list = subprocess.run(['nvme', 'list'], capture_output=True, text=True).stdout
    fio_output = subprocess.run(['fio', '--name=bw_test', '--rw=read', '--bs=128k', '--size=512m', '--numjobs=4', '--direct=1', '--ioengine=libaio', '--output-format=json'], capture_output=True, text=True).stdout
    fio_data = json.loads(fio_output)
    read_bw_mb_s = fio_data['jobs'][0]['read']['bw']
    return {
        "nvme_list": nvme_list,
        "read_bw_mb_s": read_bw_mb_s
    }
