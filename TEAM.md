# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** NguyenSyHuyKien (khớp `group_name` trong `submission/group_info.json`)
- **Level/lớp:** K5 · L3A · Track 3 · Day 25
- **Link repo nhóm:** https://github.com/devouring-blade/K5-L3A-Track3-Day25-NguyenSyHuyKien-VisionAgent

> Thông tin thành viên ở đây khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, không ghi số điện thoại, email, địa chỉ.

# Thành viên

Nhóm chỉ có **1 thành viên** (làm một mình), nên một người đảm nhận cả 4 vai trò.

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Nguyễn Sỹ Huy Kiên | 2A202603641 | Infra & Sweep Lead · Data & Probe Lead · Core Pipeline Lead · Stress Test & QA Lead | Toàn bộ: host model, tạo 13 ảnh + gold, `geometry.py`, `probe.py`, `converter.py`, `sweep.py`, `overlay.py`, `enforce_consistency`, `DEFENDED_SYSTEM_PROMPT`, chạy probe/sweep/main/stress, viết report |

> Lưu ý: `run_lab.py check` yêu cầu `members` có 3–4 người nên báo lỗi với nhóm 1 người. Đây là ràng buộc của
> template, không phải lỗi dữ liệu; mình không thêm thành viên giả.

# Cá nhân

## NguyenSyHuyKien-2A202603641

- Vai trò: cả 4 vai trò (Infra & Sweep, Data & Probe, Core Pipeline, Stress Test & QA).
- Phần đã làm (file / commit):
  - `src/lab25/geometry.py` (`iou`, `box_errors`, `prediction_errors`, `wilson_ci`), `src/lab25/probe.py`
    (`convert_with`, `infer_convention`), `submission/converter.py`, `src/lab25/sweep.py` (`find_sweet_spot`),
    `src/lab25/overlay.py`, `src/lab25/pipeline.py` (`enforce_consistency`), `src/lab25/prompts.py`
    (`DEFENDED_SYSTEM_PROMPT`), các hàm bonus trong `src/lab25/bonus.py`.
  - `tools/make_byod_images.py` (tạo 13 ảnh tự vẽ), `submission/gold.jsonl` (gán nhãn bằng `annotate_boxes.py`).
  - `tools/local_cpu_host.py`: server OpenAI-compatible giống notebook Colab nhưng chạy CPU.
  - Chạy `probe`, `sweep`, `main`, `stress`, `overlays`, `report`; viết `submission/report.md`.
- Điều đã hiểu được:
  - Không được đoán quy ước toạ độ: phải đo bằng probe (3 thang × 2 thứ tự trục) rồi mới viết converter.
  - Box là bằng chứng: decision đúng mà box sai vẫn là lỗi nguy hiểm, nên phải báo IoU@0.5, Decision và Strict Joint riêng.
  - `enforce_consistency` biến mọi đầu ra không nhất quán (quyết định không có box, box ngoài biên) thành ABSTAIN có ghi lý do,
    nên hệ thống "fail closed" thay vì tự tin sai.
  - Chữ trong ảnh là dữ liệu không tin cậy; phòng thủ 2 lớp (Zero-Trust prompt + lời gọi dò injection riêng) giảm ASR
    nhưng có thể từ chối oan, và với N=3 thì Wilson CI rất rộng nên chỉ mang tính minh hoạ.
- Khó khăn và cách xử lý:
  - Làm một mình nên phải gom cả 4 vai trò; mình làm theo thứ tự checkpoint (geometry → gold → probe → sweep → main → stress).
  - Máy không có GPU: mình viết `tools/local_cpu_host.py` dùng lại đúng API của notebook nhưng chạy CPU (chi tiết và
    giới hạn ghi trong `submission/report.md`).
