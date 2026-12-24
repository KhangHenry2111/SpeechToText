# Loi thanh chu

Ung dung web chuyen giong noi thanh van ban bang FastAPI, WebSocket va faster-whisper.

## Cai dat va chay

Can Python 3.10 den 3.14. Python 3.15 hien chua co wheel `onnxruntime` phu hop cho chuoi dependency Whisper. Tren Windows, chon Python 3.14 khi tao moi truong:

```powershell
py -3.14 -m venv .venv314
.\.venv314\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app:app --reload
```

Mo http://127.0.0.1:8000, cho phep trinh duyet truy cap micro, sau do nhan nut micro de bat dau va nhan lai de gui ban ghi.

Lan dau xu ly, faster-whisper se tai model `small` ve may. May chu chay CPU voi int8; co the chon model khac bang bien moi truong `WHISPER_MODEL` (vi du `base` de tai nhanh hon, hoac `medium` de tang do chinh xac). Thu muc model duoc cache boi faster-whisper.

## WebSocket API

Ket noi `ws://127.0.0.1:8000/ws/transcribe`, sau do gui mot JSON:

```json
{
  "audio_base64": "<du-lieu-am-thanh-ma-hoa-base64>",
  "language": "vi"
}
```

`language` nhan ma ngon ngu Whisper, mac dinh la `vi`; dung `auto` de tu nhan dien. Phan hoi thanh cong:

```json
{
  "text": "Noi dung da duoc nhan dang.",
  "language": "vi"
}
```

Moi ket noi xu ly mot ban ghi va gioi han kich thuoc am thanh 25 MB. Microphone tren trinh duyet can HTTPS hoac localhost.