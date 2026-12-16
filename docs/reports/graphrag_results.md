# GraphRAG: kế hoạch triển khai và kết quả dự kiến (27/11/2026)

Trạng thái (16/12/2026): lớp 1 đã build trên 500 công ty (§4.4); code lớp 2, truy xuất lớp 1 và bộ eval đồ thị đã xong, chưa chạy eval; lớp 2 mới chạy thử (65 claim), chờ model (§9.1). Báo cáo này mô tả cách làm, các thông số và metrics, kèm con số dự kiến. Kế hoạch thay mục 5–11 của `graphrag.md` (13/11), vì bản đó giả định có 8×H100.

Quy ước số liệu:

- **Đo**: đo thật ngày 27/11 trên Silver/Gold 500 công ty (homepc, DuckDB chỉ đọc) hoặc lấy từ run eval native.
- **Thử**: lấy từ pilot trích quan hệ trên 48 chunk (mục 5.2). Mẫu nhỏ, sai số lớn.
- **Dự kiến**: suy ra từ hai loại trên. Mỗi số ghi cách suy ra. Khi chạy thật, điền vào cột "Thực tế".

Liên quan: `native_rag_results.md` (mốc so sánh), `graphrag.md` (GraphRAG là gì, lý do chọn Neo4j), `docs/evals.md`.

## 1. Tóm tắt

- **Lý do làm:** native RAG trả lời tốt câu hỏi gói trong 1–2 đoạn (table_lookup 0,87, event_8k 0,89–1,0 đúng theo judge) nhưng kém ở câu hỏi cần nhiều công ty hoặc nhiều kỳ: ranking 0,23, aggregation 0,11–0,33. Với các câu này, recall@8 chỉ đạt 0,55–0,64 trên dev và 0,17–0,52 trên test, vì top 8 không chứa đủ bằng chứng của mọi công ty (Đo, v2).
- **Cách làm:** đồ thị 3 lớp:
  1. Lớp tất định từ Silver, không dùng LLM.
  2. LLM trích quan hệ, mỗi quan hệ kèm câu trích được code kiểm tra.
  3. Tóm tắt theo nhóm.
  Thêm công cụ tra XBRL và bộ định tuyến chọn giữa đoạn văn, số liệu và đồ thị.
- **Lớp 1 (Đo):** 500 công ty, 40.819 filing, 40.891 sự kiện 8-K, 3.341 phân khúc, 5.460 dòng sản phẩm, 4.231 quan hệ địa lý, 3.900 thương vụ mua lại, 1.525 vụ kiện, 17.941 dẫn chiếu giữa các filing, 192 nghìn giá trị doanh thu theo phân khúc/sản phẩm/vùng, 286 nghìn giá trị cho 30 chỉ tiêu chính. Các truy vấn đếm chạy hết khoảng 10 phút. Dự kiến đồ thị lớp 1 có khoảng 60 nghìn node và 125 nghìn cạnh.
- **Lớp 2:**
  - Thử 48 chunk: 3,3 quan hệ mỗi chunk, câu trích hợp lệ 159/159. Soi tay 60 cạnh không thuộc loại rủi ro: khoảng 68% đúng, sai chủ yếu do dùng nhầm loại quan hệ.
  - Dự kiến sau khi sửa schema và thêm lượt kiểm chứng: precision 0,85–0,92.
  - Phạm vi lõi 296 nghìn chunk duy nhất (Đo). Gói miễn phí hiện tại không đủ (mục 9.2).
- **Câu trả lời (Dự kiến, dev):**
  - ranking 0,23 → 0,70–0,85;
  - calc 0,54 → 0,75–0,85;
  - aggregation 0,11–0,33 → 0,50–0,70;
  - các loại native đang tốt giữ nguyên ±0,03;
  - tổng đúng 0,80 → 0,85–0,90.
  Theo dự kiến, phần lớn mức tăng đến từ công cụ XBRL và lớp 1, không cần LLM trích.

## 2. Vì sao cần GraphRAG: điểm yếu của native RAG (Đo)

Nguồn: eval câu trả lời dev 500 công ty (run `20261126-051638_answers_s500_v2dev_answers`, 256 dòng có chấm, judge Qwen 3.8 27B; lẫn 145 dòng query model rơi về luật cứng, nên là số tạm) và retrieval dev/test (`…_b5_rr4b`).

| Loại câu | Câu dev / test | judge.correct en / vi | recall@8 dev en / vi | recall@8 test en / vi | Vì sao native vướng |
|---|---|---|---|---|---|
| ranking | 18 / 5 | 0,23 / 0,23 | 0,57 / 0,59 | 0,52 / 0,47 | Cần số của 3–5 công ty cùng kỳ; top 8 thiếu công ty |
| aggregation | 11 / 2 | 0,33 / 0,11 | 0,55 / 0,64 | 0,33 / 0,17 | Cần một câu trả lời cho mỗi công ty |
| calc | 27 / 9 | 0,54 / 0,57 | 0,74 / 0,74 | 0,67 / 0,67 | Cần 2 số đúng kỳ, rồi tính |
| compare_companies | 9 / 4 | 0,67 / 0,33 | 0,83 / 0,83 | 0,88 / 0,75 | Hai công ty, hai nguồn |
| temporal_change | 2 / 5 | 0,00 / 0,50 | 1,00 / 1,00 | 0,90 / 0,80 | Chuỗi nhiều kỳ |
| Thẻ `graph` | 13 / 10 | 0,45 / 0,18 | 0,62 / 0,69 | 0,87 / 0,83 | Quan hệ giữa các thực thể |
| table_lookup | 16 / 6 | 0,87 / 0,87 | 0,94 / 1,00 | 1,00 / 1,00 | Native tốt |
| event_8k | 9 / 6 | 0,89 / 1,00 | 1,00 / 1,00 | 1,00 / 1,00 | Native tốt |

Ví dụ (dev):
- **t0031** (aggregation, vi): "Bốn công ty FedEx, Rollins, HII, Uber có nhắc công đoàn trong Item 1 không?". Native trả lời cả 4 có; judge không chấm đúng vì Uber không nhắc. Câu này cần đúng một đoạn Item 1 cho mỗi công ty, nhưng top 8 trộn đoạn của nhiều công ty.
- **t0039** (compare_companies, vi): "So sánh tổng tài sản NVIDIA và Medtronic". Native báo không có số của NVIDIA, trong khi fact `Assets` có trong XBRL.

## 3. Kiến trúc

```
Silver (Iceberg) ──► Lớp 1: trích tất định (DuckDB) ─────────────────┐
Gold chunks ──► chọn chunk theo section ──► Lớp 2: LLM trích + gleaning│
                                        ──► kiểm câu trích (code)      │
                                        ──► kiểm chứng (model khác)    ├─► Gold graph_rag.* ─► Neo4j
                                        ──► hợp nhất thực thể ─────────┤
Lớp 3: tóm tắt nhóm (ngành × rủi ro × năm) ────────────────────────────┘

Câu hỏi ─► query model (công ty, kỳ, loại câu) ─► bộ định tuyến
   ├─ đoạn văn    → native RAG (Qdrant, đã có)
   ├─ số liệu     → công cụ XBRL (bảng chỉ tiêu Gold, SQL theo mẫu)
   ├─ quan hệ     → Cypher theo mẫu trên Neo4j (+ chunk bằng chứng qua chunk_id)
   └─ tổng hợp    → tóm tắt nhóm (lớp 3)
   ─► gộp bằng chứng ─► generator trả lời có trích dẫn [n]
```

Nguyên tắc (giữ từ `graphrag.md` §4):
1. Dữ liệu đã có dạng cấu trúc thì lấy tất định.
2. Mỗi cạnh do LLM trích phải kèm câu trích nguyên văn, và code kiểm tra câu đó có trong chunk.
3. Schema và danh mục cố định.
4. Lưu từng khẳng định gắn với filing và kỳ.
5. Gold là nguồn gốc; Neo4j nạp lại được.
6. Đo bằng eval, chỉ sửa theo dev.

## 4. Lớp 1: đồ thị tất định từ Silver

### 4.1 Node và cạnh (Đo, 500 công ty)

| Node / cạnh | Số lượng | Nguồn Silver | Ghi chú |
|---|---|---|---|
| Company | 500 (600 CIK tính cả đồng đăng ký) | `filings`, `filing_entities` | 188 mã SIC, 47 bang; GICS 11 ngành từ holdings IVV |
| Filing | 40.819 (10-K 2.445, 10-Q 7.344, 8-K 31.030) | `filings` | 29/09/2021 → 29/09/2026 |
| Văn bản có chữ | 66.192 (40.819 chính + 25.373 EX-99) | `documents` | |
| Section | 324.969 (185.097 item) | `sections` | Không nạp Neo4j; dùng để nối claim với mục |
| Sự kiện 8-K (Filing → loại item) | 40.891, 25 loại (không tính 9.01) | `sections` | 2.02 kết quả KD 10.198; 8.01 7.710; 7.01 7.109; 5.02 lãnh đạo 5.917; 1.01 hợp đồng 3.042; 5.07 bỏ phiếu 2.494; 2.03 nợ 2.007; 2.01 M&A hoàn tất 201 |
| Company → Segment | 3.341 (456 công ty) | `xbrl_dimensions` `StatementBusinessSegmentsAxis` | |
| Company → Product line | 5.460 (448 công ty) | `ProductOrServiceAxis` | |
| Company → Geography | 4.231 (452 công ty, 1.171 member) | `StatementGeographicalAxis` | Mã ISO (US 367 công ty, CN 101, GB 112, JP 64) và vùng (EMEA, Asia Pacific): dự kiến chuẩn hóa về khoảng 250 node |
| Company → Major customer | 1.143 (245 công ty) | `MajorCustomersAxis` | **Phần lớn ẩn danh** (`OneCustomerMember` 35 công ty, `CustomerAMember` 17): tên khách hàng thật phải lấy từ văn bản (lớp 2) |
| Company → Acquisition | 3.900 (435 công ty) | `BusinessAcquisitionAxis` | Nhiều member là nhóm (`SeriesOfIndividuallyImmaterial…` 86 công ty, `A2023AcquisitionsMember`); tên thương vụ cụ thể chỉ có một phần |
| Company → Legal case | 1.525 (244 công ty) | `LitigationCaseAxis` | |
| Company → Person | 2.104 (310 công ty) | `IndividualAxis` | Chủ yếu là lãnh đạo trong bảng thù lao |
| Company → Debt instrument | 20.071 (479 công ty) | `DebtInstrumentAxis` | Tùy chọn, cho câu về nợ |
| Filing → Filing (dẫn chiếu exhibit) | 17.941 cạnh (33.283/107.791 dẫn chiếu trỏ vào filing trong corpus) | `exhibits` | Ví dụ: 10-K dẫn chiếu hợp đồng tín dụng trong 8-K cũ |
| Công ty đồng nộp | 224 cặp CIK, 2.731 filing | `filing_entities` | |
| Doanh thu theo nhánh (thuộc tính cạnh) | 192.745 giá trị (sản phẩm 92.680, vùng 57.272, phân khúc 41.974, khách hàng 4.819) | `xbrl_facts` + dimension | Giá trị theo kỳ trên cạnh |
| Chỉ tiêu chính (công cụ XBRL) | 286.258 giá trị, 30 chỉ tiêu, 500 công ty (~570 mỗi công ty) | `xbrl_facts` không dimension | Không nạp Neo4j; bảng Gold cho SQL |
| Cấu trúc chỉ tiêu (calculation) | 301.848 cặp khác nhau (từ 1.558.830 arc) | `xbrl_relationships` | `graphrag.md` dự đoán 1–3 tr; thực tế 0,3 tr |

Thời gian truy vấn (Đo, homepc, giới hạn 3 GB RAM DuckDB): toàn bộ khoảng 10 phút. Doanh thu theo nhánh 310 s, chỉ tiêu 92 s, phần còn lại dưới 40 s mỗi truy vấn.

### 4.2 Tổng lớp 1 nạp Neo4j (Dự kiến từ 4.1)

| | Số lượng | Cách tính |
|---|---|---|
| Node | ~60.000 (~80.000 nếu có Debt) | 600 công ty + 40.819 filing + 25 loại sự kiện + 199 ngành + 3.341 + 5.460 + ~250 vùng + 1.143 + 3.900 + 1.525 + 2.104 |
| Cạnh | ~125.000 (~145.000 nếu có Debt) | Cộng các dòng cạnh ở 4.1 |
| Kiểm tra | `graph.layer1_consistency` = 0 FAIL | Code đếm lại so với Silver, như audit Silver; dữ liệu tất định nên đây là điều kiện bắt buộc |

### 4.3 Tùy chọn: EX-21 (danh sách công ty con)

Có 2.509 văn bản EX-21 trong bảng Silver `documents` (Đo), nhưng Silver chưa parse text của chúng. Parse bản mới nhất của mỗi công ty: **Dự kiến** 25–75 nghìn cạnh `SUBSIDIARY_OF`, chính xác gần tuyệt đối (giả định 50–150 công ty con mỗi công ty, chưa đếm). Cần mở lại Silver (thêm stage). Quyết định đang mở.

### 4.4 Kết quả lớp 1 (Thực tế, 07/12/2026, 500 công ty)

Code: `scripts/graph_rag/build_layer1.py` (mô hình và quy tắc: `docs/data/graph_rag_model.md`; bằng chứng profiling: `docs/plans/graphrag_layer1_spec.md` §2). Tất định, không LLM, đọc Silver chỉ đọc, mỗi lần chạy thay toàn bộ 7 bảng Gold `graph_rag.*` trong `data/gold` trên homepc.

| Bảng | Số dòng | Ghi chú |
|---|---|---|
| `companies` | 600 | 500 công ty trong universe + 100 CIK đồng đăng ký; lịch tài chính mỗi CIK |
| `members` | 24.382 | 21.985 `entity`; 175 vùng địa lý chuẩn dùng chung (mã quốc gia/bang), còn lại riêng từng công ty |
| `company_members` (cạnh) | 27.008 | 24.399 cạnh tới node `entity` |
| `metric_values` | 526.386 (35 chỉ tiêu; 505.074 với 32 chỉ tiêu ban đầu) | 278.821 tổng công ty + 247.565 theo member; 173.513 FY + 352.873 quý |
| `filing_events` | 40.891 | 25 loại item 8-K, 30.754 filing |
| `filing_references` | 17.941 | khớp số đo ở 4.1 |
| `co_registrants` | 102 | 52 công ty nộp; 4.1 đếm 224 theo cách khác (có cả cặp hai chiều) |

Cạnh theo loại (cạnh tới `entity` / tổng / số công ty): SELLS 4.763 / 5.396 / 448; OPERATES_IN 3.580 / 4.210 / 452; ACQUIRED 3.537 / 3.833 / 435; HAS_SEGMENT 2.636 / 3.072 / 456; INVESTS_IN 2.331 / 2.437 / 303; HAS_ENTITY 2.257 / 2.296 / 324; HAS_PERSON 2.003 / 2.004 / 310; PARTY_TO 1.495 / 1.507 / 244; HAS_COUNTERPARTY 1.116 / 1.139 / 244; HAS_CUSTOMER 681 / 1.114 / 245 (khách hàng phần lớn ẩn danh, như dự kiến ở 4.1).

So với dự kiến 4.2: node member 24.382 (dự kiến ~18.000 member trong ~60.000 node gồm cả filing); cạnh công ty → member 27.008. Phần chênh là ba trục thêm vào (Investee, LegalEntity, Counterparty: 7.872 cạnh). Gộp tên đổi qua các năm (`GoogleCloudMember` → `GoogleCloudSegmentMember`, `Zynga` → `ZyngaInc`) làm số phân khúc giảm từ 3.341 xuống 3.072.

**Kiểm tra (audit, chạy cuối mỗi lần build): 0 FAIL.**
- PASS: khóa duy nhất ở cả 7 bảng; không cạnh mồ côi; mọi giá trị khớp fact Silver gốc (giá trị, concept, kỳ), cả sau khi thêm 3 chỉ tiêu ở §8.6.
- WARN `fiscal_calendar`: 99/9.787 filing 10-K/10-Q (1,01%; ngưỡng FAIL 2%) có nhãn kỳ khác nhãn DEI của chính filer. Đã soi từng công ty: đều là lỗi khai báo của filer (Berkley, PPL, Mettler ghi năm lùi; Disney, Dell, BXP ghi "FY" trong 10-Q; Seagate ghi FY2027 cho năm 2025). Riêng Ferguson đổi tháng kết thúc năm (7 → 12): 2 filing.
- Độ phủ năm tài chính gần nhất của 500 công ty: revenue 98,2%, net income 99,6%, total assets 99,6%. Thiếu revenue 9 công ty, đều do dữ liệu nguồn: 4 ngân hàng không tag tổng doanh thu (Fifth Third, Regions, Truist, Synchrony); APA và Vivmark dùng concept riêng; L3Harris tag doanh thu cả năm FY2025 bằng context quý 4 ngay trong 10-K; ExxonMobil Holdings và Honeywell Aerospace là pháp nhân mới, chưa nộp 10-K.

**Đối chiếu tay (agent review độc lập, so với số công bố):** đúng cho Walmart (năm tài chính kết thúc tháng 1), Costco và Kroger (năm 52/53 tuần, quý 16 tuần), JPMorgan, Progressive, PPL, GE Aerospace, Apple, NVIDIA (tổng doanh thu phân khúc bằng tổng công ty). Sau khi sửa (mục dưới) cũng đúng cho General Mills, BlackRock, NetApp, Ares, Duke, NextEra, American Water và Williams.

**Thời gian (homepc, 12 luồng, DuckDB 8 GB):** dựng khoảng 2 phút khi cache đĩa đã ấm, khoảng 5 phút khi đĩa lạnh (bước nặng nhất là lọc fact chỉ tiêu: 85–165 s); cả audit khoảng 10–12 phút. Dự kiến ở 8.5 là 10–15 phút.

**Lỗi gặp phải và cách khắc phục** (tìm qua 3 lần build thử và review độc lập):

| Lỗi | Ví dụ | Sửa |
|---|---|---|
| Kỳ trượt 12 tháng (TTM) trong 10-Q bị gán thành FY | Amazon có FY2026 giả | FY phải kết thúc đúng tháng cuối năm tài chính |
| Instant ngày bất kỳ bị làm tròn thành kỳ | Goodwill Waters ngày mua lại 09/02/2026 thành FY2026 | Instant chỉ được gán kỳ khi trùng ngày kết thúc một kỳ (duration) của chính công ty |
| Ưu tiên filing mới nhất làm lẫn concept | Equity gồm NCI, cash gồm tiền hạn chế lấy từ filing sau: 4.327 + 2.692 dòng | Concept trước, filing mới nhất sau: còn 329 + 245 dòng thật sự bị trình bày lại |
| Concept chỉ có trong thuyết minh thắng tổng doanh thu | General Mills 2.038 thay vì 19.857 triệu USD (doanh thu liên doanh tag thiếu trục); utility lấy doanh thu hợp đồng thay vì tổng | Ưu tiên concept nằm trên báo cáo tài chính chính (role EDGAR `- Statement -`) |
| Offset năm tài chính sai khi filer ghi lệch | CrowdStrike: 3/5 10-K ghi lùi một năm, 15 filing lệch | Tính mode trên cả 10-K và 10-Q |
| Quý 16 tuần bị bỏ | Kroger không có Q1 | Quý dài 80–115 ngày |
| Regex vai trò quá rộng | Công ty con Con Edison bị coi là `aggregate`; Walmart, Red Bull bị coi là nhóm khách hàng | Neo `^` và thu hẹp mẫu; thêm nhóm vùng (`NonUs`, `International`) |
| Chuẩn hóa tên xóa "Member" ở giữa tên | Costco `MembershipMember` thành "ship" | Chỉ bỏ hậu tố; bỏ thêm hậu tố pháp lý (Inc, LLC, Corp…; giữ LP) |

**Giới hạn còn lại (đã biết, chưa sửa):**
- Mẫu 120 node `entity` có khoảng 17% là tên chung chung chứ không phải thực thể (`DIYCustomer`, `HVAC`). Đây là lỗi rẻ hơn so với giấu một tên thật.
- Giá trị theo member có thể lấy từ các filing khác nhau (trình bày lại sau spin-off): chỉ cộng các giá trị trong cùng một `source_filing_id`.
- `value_first_reported` khác `value` ở 21.001 dòng. Đó là trình bày lại thật (Honeywell FY2024 38,5 → 34,7 tỷ sau spin-off Solstice).

## 5. Lớp 2: LLM trích quan hệ

### 5.1 Phạm vi (Đo, chunk văn bản 500 công ty)

| Section | Chunk | Chunk khác nhau (bỏ trùng text) | Token (sau bỏ trùng, ước tính) | Trích? |
|---|---|---|---|---|
| 10-K business (Item 1) | 94.305 | 82.628 | ~25,3 tr | Có: khách hàng, nhà cung cấp, đối thủ, đối tác, sản phẩm |
| 8-K event (item) | 71.007 | 65.737 | ~18,6 tr | Có: lãnh đạo, hợp đồng, M&A, nợ |
| risk_factors (10-K + 10-Q) | 167.254 | 126.666 | ~48,2 tr | Có: `EXPOSED_TO` → danh mục rủi ro |
| legal_proceedings | 12.857 | 6.834 | ~1,4 tr | Có: vụ kiện, bên liên quan |
| governance (10-K Item 10–14) | 18.348 | 14.630 | ~3,0 tr | Thấp: thường chỉ dẫn chiếu sang proxy (thử: 1/8 chunk có quan hệ) |
| **Lõi (5 dòng trên)** | **363.771** | **296.495** | **~96,5 tr** | |
| ex99 (thông cáo) | 457.728 | 368.894 | ~113 tr | Chỉ thông cáo M&A, đối tác, lãnh đạo: lọc bằng từ khóa, dự kiến ~15% → ~55 nghìn chunk |
| Thuyết minh BCTC (text) | 485.106 | 382.998 | ~110 tr | Chỉ thuyết minh M&A, nợ, cam kết, kiện tụng: dự kiến ~20% → ~77 nghìn chunk |
| **Đầy đủ** | | **~428.000** | **~136 tr** | |
| Không trích | cover 293k, signatures 77k, exhibits 81k, MD&A 456k, chunk bảng 1,38 tr | | | Số liệu bảng đã có ở lớp 1 / XBRL |

Bỏ trùng giảm 18% số chunk ở phạm vi lõi (Đo). legal_proceedings trùng nhiều nhất (47%); risk factors đứng thứ hai (24%), vì 10-Q chép lại 10-K.

### 5.2 Pilot (Thử, 27/11)

- 48 chunk văn bản trên `data/` (5 công ty), mỗi section 8 chunk.
- Model Qwen 3.8 27B trên Cerebras (profile `chat.judge`), JSON theo schema cố định, 13 loại quan hệ.
- Script ở scratchpad, sẽ chuyển thành code khi làm thật.

| Section | Quan hệ / chunk | Chunk có quan hệ | Token ra / chunk | Loại chính |
|---|---|---|---|---|
| business | 2,62 | 7/8 | 5.068 | OPERATES_IN, sản phẩm |
| 8k_event | 2,00 | 5/8 | 2.141 | PARTY_TO, DIRECTOR_OF, OFFICER_OF |
| ex99 | 4,25 | 5/8 | 4.202 | EXPOSED_TO (câu cảnh báo), PARTNER_OF |
| risk_factors | 8,25 | 8/8 | 8.412 | EXPOSED_TO |
| legal_proceedings | 2,62 | 8/8 | 4.601 | PARTY_TO (vụ kiện) |
| governance | 0,12 | 1/8 | 641 | |
| **Tổng** | **3,31** | **34/48** | **4.178 (trung vị 2.921)** | EXPOSED_TO 99, PARTY_TO 24, OPERATES_IN 18, SUPPLIER_OF 12 |

- Không lỗi JSON. Trễ trung bình 2,4 s mỗi chunk (p95 5,5 s). Token vào 961 mỗi chunk.
- `edge.quote_valid` = **159/159**: mọi câu trích có nguyên văn trong chunk (so sau khi chuẩn hóa khoảng trắng và dấu nháy).
- Soi tay 60 cạnh không thuộc loại rủi ro (Claude soi, chỉ để tham khảo, chưa phải bộ chuẩn): **41/60 đúng (0,68)**. Lỗi:
  - 11 cạnh dùng `SUPPLIER_OF` cho sản phẩm của chính công ty (Amazon → Kindle). Schema thiếu quan hệ `OFFERS`.
  - 4 cạnh gán thị trường chung chung thành Segment ("AI markets", "CSP market").
  - 3 cạnh `OPERATES_IN` lấy từ câu không nói điều đó.
  - 1 cạnh có câu trích bị cắt, không chứa chức danh (CFO).
- Thêm `OFFERS` và chỉ cho Segment khớp với phân khúc XBRL thì còn 4/60 lỗi (0,93 trên mẫu này). Trùng lặp (Epic v. Apple trích 2 lần với tên khác nhau) là việc của bước hợp nhất thực thể.
- Rủi ro: 99 cạnh `EXPOSED_TO` có **89 tên khác nhau** (86 nếu bỏ phân biệt hoa/thường) ("Demand softening", "Antitrust Risk"…). Cần danh mục rủi ro cố định khoảng 50 loại, và cho LLM chọn mã trong danh mục, đúng như kế hoạch.
- Model suy luận sinh ~4.200 token mỗi chunk, trong khi phần JSON chỉ khoảng 350–450 token. Chạy thật cần tắt suy luận hoặc dùng model không suy luận.

### 5.3 Quy trình và schema

- **Loại node:** Company (CIK hoặc ID nội bộ), Person, Product, Segment, Geography, RiskCategory (~50 loại cố định), Agreement, LegalCase, Event.
- **Loại quan hệ:** `SUPPLIER_OF`, `CUSTOMER_OF`, `COMPETES_WITH`, `PARTNER_OF`, `SUBSIDIARY_OF`, `ACQUIRED`/`DIVESTED`, `OFFICER_OF`/`DIRECTOR_OF` (kèm chức danh), `OPERATES_IN`, `OFFERS` (mới, sau pilot), `EXPOSED_TO`, `PARTY_TO`, `LENDER_TO`.
- **Bốn lượt:**
  1. Trích: chunk + metadata (công ty, form, kỳ); "we" gán về CIK của công ty nộp.
  2. Gleaning: hỏi lại các quan hệ còn sót, chỉ ở business và 8k_event.
  3. Code kiểm câu trích; một model khác họ kiểm câu trích có nói đúng quan hệ không, rồi cho điểm.
  4. Hợp nhất thực thể:
     - tất định: CIK, ticker, tên cũ trong danh bạ công ty;
     - gom ứng viên bằng tên chuẩn hóa và embedding;
     - LLM phân xử cặp khó;
     - người duyệt top vài trăm lần gộp ảnh hưởng nhiều cạnh nhất.
- Phiên bản `extractor_version` gắn với prompt, model và schema, giống `rules_version` của Silver.

### 5.4 Quy mô lớp 2 (Dự kiến)

| | Lõi | Đầy đủ | Cách tính |
|---|---|---|---|
| Chunk đọc | 296 nghìn | ~428 nghìn | 5.1 |
| Claim thô | ~1,4 tr | ~1,8 tr | Chunk khác nhau × số quan hệ/chunk của pilot theo section; thuyết minh BCTC giả định 2/chunk |
| trong đó `EXPOSED_TO` | ~1,05 tr | ~1,2 tr | risk_factors 126.666 × 8,25 |
| Claim còn lại sau kiểm (precision mục tiêu) | ~1,1–1,3 tr | ~1,4–1,6 tr | Loại câu trích sai và cạnh bị kiểm chứng bác (10–20%) |
| Cạnh tổng hợp nạp Neo4j | ~0,25–0,4 tr | ~0,3–0,5 tr | Gộp claim lặp qua các năm; `EXPOSED_TO` gộp về (công ty, loại rủi ro), tối đa 500 × 50 = 25 nghìn, năm là thuộc tính |
| Thực thể sau hợp nhất | ~60–100 nghìn | ~90–150 nghìn | Claim không thuộc rủi ro (lõi ~0,37 tr, đầy đủ ~0,6 tr) × ~40% có tên đối tượng mới × ~1/2 sau gộp ≈ 73 nghìn / 120 nghìn |

### 5.5 Tổng đồ thị phục vụ (Dự kiến)

| | Lớp 1 | Lớp 2 | EX-21 (tùy chọn) | Tổng |
|---|---|---|---|---|
| Node | ~60 nghìn | ~60–150 nghìn | ~25–75 nghìn | ~0,15–0,3 tr |
| Cạnh | ~125 nghìn | ~0,25–0,5 tr | ~25–75 nghìn | ~0,4–0,7 tr |
| Neo4j | | | | Kho < 1 GB, RAM 2–3 GB (heap 1 GB + page cache): chạy cùng Qdrant trên homepc 15 GB được |

Nhỏ hơn nhiều so với ước tính ở `graphrag.md` (2–5 tr node, 10–30 tr cạnh). Lý do: claim đầy đủ ở lại Iceberg, chỉ cạnh tổng hợp được nạp vào Neo4j, và lớp 1 đo thật nhỏ hơn dự đoán.

## 6. Lớp 3: tóm tắt nhóm (Dự kiến)

- Nhóm: ngành GICS (11) × loại rủi ro (~50) × năm (5) = tối đa 2.750 nhóm. Nhóm có dữ liệu dự kiến khoảng 1.500–2.000.
- Mỗi nhóm: model viết tóm tắt từ claim và câu trích của nhóm, có trích dẫn, rồi kiểm chứng như lượt 3. Đầu vào khoảng 20–50 nghìn token mỗi nhóm, tức 30–100 tr token tổng.
- Cụm Leiden làm song song để so sánh (Neo4j GDS).
- Làm cuối cùng, chỉ khi bộ eval có đủ câu tổng hợp toàn cục.

## 7. Lưu trữ: Gold `graph_rag.*` (Dự kiến)

Lớp 1 đã dựng với 7 bảng, gọn hơn bảng dưới: `companies`, `members`, `company_members`, `metric_values` (gộp `company_metrics` và `dimension_values`), `filing_events`, `filing_references`, `co_registrants`. Chưa làm `concept_edges` (§4.4).

| Bảng | Grain | Số dòng dự kiến | Lớp |
|---|---|---|---|
| `companies` | 1 CIK | 600 | 1 |
| `filing_events` | 1 filing × item 8-K | 40.891 | 1 |
| `company_dimensions` | 1 công ty × trục × member (phân khúc, sản phẩm, vùng, khách hàng, M&A, vụ kiện, người) | ~22.000 | 1 |
| `dimension_values` | 1 member × chỉ tiêu × kỳ | ~193.000 | 1 |
| `company_metrics` | 1 công ty × chỉ tiêu × kỳ | ~286.000 | 1 (công cụ XBRL) |
| `filing_references` | 1 cặp filing | ~17.900 | 1 |
| `concept_edges` | 1 cặp chỉ tiêu calculation | ~302.000 | 1 |
| `entities`, `entity_aliases` | 1 thực thể / 1 tên gốc | ~70–120k / ~150–240k | 2 |
| `claims` | 1 khẳng định (câu trích, chunk_id, filing, kỳ, điểm, phiên bản) | ~1,1–1,6 tr | 2 |
| `edges` | 1 cạnh tổng hợp (`first_seen`, `last_seen`, số filing ủng hộ) | ~0,3–0,5 tr | 2 |
| `risk_taxonomy` | 1 loại rủi ro | ~50 | 2 |
| `group_summaries` | 1 nhóm | ~1.500–2.000 | 3 |

Neo4j nạp từ `companies`, `filing_events`, `company_dimensions`, `filing_references`, `entities`, `edges` và `group_summaries`. `claims` và `company_metrics` ở lại Iceberg/DuckDB.

## 8. Metrics đánh giá và kết quả dự kiến

### 8.1 Chất lượng đồ thị

| Metric | Đo gì | Cách đo | Ngưỡng | Dự kiến | Căn cứ | Thực tế |
|---|---|---|---|---|---|---|
| `graph.layer1_consistency` | Lớp 1 khớp Silver | Code đối chiếu số node/cạnh, giá trị fact, không cạnh mồ côi | 0 FAIL | 0 FAIL | Tất định, như audit Silver | 0 FAIL, 1 WARN (07/12, §4.4) |
| `edge.quote_valid` | Câu trích có trong chunk | Code, 100% cạnh | ≥ 0,95 | 0,97–1,00 | Pilot 159/159 | |
| `edge.precision` | Cạnh đúng | Chấm tay 300–500 cạnh, lấy mẫu theo loại quan hệ | ≥ 0,90 | 0,85–0,92 | Pilot 0,68 (soi tay 60 cạnh) → 0,93 nếu sửa schema; trừ hao mẫu nhỏ | |
| `edge.recall` | Không sót quan hệ | Chấm hết quan hệ trong ~50 đoạn, so với đã trích | ≥ 0,70 | 0,65–0,80 | Pilot chưa đo; gleaning tăng recall | |
| `risk.mapping_accuracy` | Gán đúng loại rủi ro | Chấm 200 cạnh `EXPOSED_TO` | ≥ 0,85 | 0,85–0,90 | Pilot: 86 tên tự do/99 cạnh, nên bắt buộc dùng danh mục | |
| `entity.false_merge` | Gộp nhầm | Chấm ~300 cặp | ≤ 0,02 | 0,01–0,03 | Công ty có CIK gộp tất định; rủi ro nằm ở công ty tư nhân và sản phẩm | |
| `entity.missed_merge` | Gộp sót | Như trên | ≤ 0,10 | 0,05–0,10 | Ví dụ "Epic v. Apple" ở pilot trích 2 tên khác nhau | |
| `edge.time_valid` | Kỳ của cạnh đúng | Trên mẫu chấm tay | ≥ 0,90 | 0,90–0,95 | Kỳ lấy từ filing (tất định), không do LLM đoán | |

### 8.2 Định tuyến và truy xuất

| Metric | Dự kiến | Căn cứ | Thực tế |
|---|---|---|---|
| `route.accuracy` (đúng công cụ) | 0,88–0,95 | Query model đã đọc đúng công ty 0,98 (Đo); loại câu có tín hiệu rõ (xếp hạng, so sánh, "những công ty nào") | |
| `cypher.valid` / `cypher.nonempty` | ≥ 0,98 / 0,85–0,95 | Cypher theo mẫu dựng sẵn, LLM chỉ điền tham số | |
| `answer_set.recall` (câu dạng danh sách) | 0,65–0,80 | Bị chặn bởi `edge.recall` | |
| Bằng chứng đủ cho ranking (thay cho recall@8) | 0,90–0,95 (từ 0,57) | Mỗi công ty có fact XBRL làm bằng chứng; cả 500 công ty có ít nhất một trong 30 chỉ tiêu (Đo; độ phủ từng chỉ tiêu chưa đo) | |

### 8.3 Câu trả lời (dev v2, judge.correct, en / vi)

Cột Native theo loại lấy từ 256 dòng có chấm, trong đó 145 dòng query model rơi về luật cứng (đúng 57%). Vì vậy chúng thấp hơn mức của dòng sạch; dòng sạch theo loại có quá ít câu (2–12) để dùng riêng. Dòng Tổng dùng 116 dòng sạch.

| Loại | Native (Đo) | Kết hợp (Dự kiến) | Căn cứ | Thực tế |
|---|---|---|---|---|
| ranking | 0,23 / 0,23 | 0,70–0,85 | Đáp án ranking của v2 tính từ XBRL; công cụ XBRL trả đủ số cho mọi công ty; rủi ro là chọn sai chỉ tiêu hoặc lệch kỳ tài chính | |
| calc | 0,54 / 0,57 | 0,75–0,85 | Phép tính làm bằng code trên fact, không để LLM tính | |
| compare_companies | 0,67 / 0,33 | 0,80–0,90 | Như ranking, 2 công ty | |
| aggregation | 0,33 / 0,11 | 0,50–0,70 | Truy xuất riêng cho từng công ty theo danh sách từ đồ thị, cộng claim; thấp hơn ranking vì cần đọc văn bản | |
| temporal_change | 0,00 / 0,50 (2 câu) | 0,60–0,80 | Chuỗi kỳ từ `company_metrics`; mẫu quá nhỏ | |
| false_premise | 0,64 / 0,36 | 0,70–0,80 | Giá trị tính sẵn giúp bác tiền đề sai | |
| Thẻ `graph` | 0,45 / 0,18 | 0,65–0,80 | Gộp các dòng trên | |
| table_lookup, event_8k, fact, list | 0,87–1,00 | Như native ±0,03 | Định tuyến về native; mất tối đa ~3% nếu định tuyến nhầm | |
| **Tổng dev** | 0,80 (116 dòng sạch; 0,66 trên cả 256 dòng) | **0,85–0,90** | Lấy mức của dòng sạch theo loại (ranking 0,57, calc 0,67, compare 0,71, aggregation 0,17, temporal 0,25, false_premise 0,50), nâng 80/155 câu dev thuộc loại yếu lên giữa khoảng dự kiến: +0,11; trừ 0,03 định tuyến nhầm trên 75 câu loại mạnh: −0,015. Kết quả ≈ 0,89, hạ cận dưới vì 116 dòng sạch là mẫu lệch (các câu chạy trước) | |
| `judge.faithful` | 0,76 | 0,80–0,85 | Fact XBRL và câu trích là bằng chứng ngắn, rõ | |

Bộ câu hỏi quan hệ mới (Dự kiến, mục 8.4): native 0,30–0,45, kết hợp 0,60–0,75. Mức trần bằng khoảng recall cạnh × precision × định tuyến ≈ 0,7 × 0,9 × 0,92.

### 8.4 Bộ eval cho đồ thị

Thêm vào v2 (cùng chia dev/test theo hash; chỉ sửa theo dev), khoảng 120 câu:
- 30 relation, 25 multi_hop, 25 aggregation, 20 ranking, 20 temporal.
- Đáp án tính tất định từ lớp 1 khi có thể, như v2 tính calc/ranking từ XBRL. Ví dụ: "những công ty báo doanh thu tại Trung Quốc năm FY2025" (101 công ty có member `CN`), "công ty nào nộp 8-K 5.02 trong Q1 2024 ở ngành X".
- Câu cần lớp 2 do writer viết từ claim đã chấm tay.
- Chạy 3 cấu hình (native / graph / kết hợp), so sánh bằng `eval_answers.py --compare` (sign-flip test ghép cặp, numpy, 10.000 lần rút).
- **Trạng thái (16/12/2026): code xong, chưa chạy.** Spec `docs/plans/graphrag_layer1_retrieval_eval_spec.md` (Part 0 là bản chốt). Bộ câu lớp 1: `--plan v2graph`, 120 task (relation 30, aggregation 25, ranking 20, multi_hop 25, temporal_change 20), đáp án `GraphAnswer` tính bằng code, nằm ở `evals/sets/v2/graph/` (`v2/questions.jsonl` giữ nguyên); chấm `answer.item_recall`/`set_f1`/`exact`, `context.answer_items` (`src/evals/graph_match.py`). Truy xuất lớp 1: `--layer1-gold-dir`, `--universe-bronze-dir`, `--no-text` (`docs/data/native_rag_model.md` §7 bước 9). Câu cần lớp 2 chưa làm. Còn chờ: ổ DATA (Gold/Bronze 500 công ty) để lấy mẫu, writer Claude Sonnet, server model cho các lượt eval.

### 8.5 Hệ thống

| Metric | Native (Đo) | Kết hợp (Dự kiến) | Căn cứ |
|---|---|---|---|
| Trễ truy xuất / câu | ~10–11 s (rerank 4B 8,8 s) | 3–5 s cho câu định tuyến sang XBRL/đồ thị; như native cho câu đoạn văn | SQL trên bảng Gold < 1 s; Cypher theo mẫu < 0,2 s; không cần rerank |
| Dựng lớp 1 | – | ~10–15 phút | Truy vấn đo hết ~10 phút |
| Nạp Neo4j từ Gold | – | < 10 phút | ~0,5 tr cạnh |
| Token lớp 2 (lõi, tắt suy luận) | – | vào ~0,3 tỷ, ra ~0,13 tỷ | 296 nghìn chunk × (1.000 vào, ~450 ra); bật suy luận như pilot: ra ~1,24 tỷ |

### 8.6 Bước 2: công cụ chỉ tiêu (Thực tế, 07/12/2026; eval chưa chạy)

- **Đã làm:**
  - Query model trả thêm `metrics` (mã trong 35 chỉ tiêu lớp 1; 3 chỉ tiêu `operating_expenses`, `accounts_receivable`, `inventory` thêm sau khi soát câu dev). Trường này chỉ có khi bật `--metrics-gold-dir`, nên prompt và cache của mốc native giữ nguyên.
  - Retriever lấy số tổng công ty từ `graph_rag.metric_values`, mỗi công ty một passage, đặt trước đoạn văn native. Generator không đổi.
  - Chi tiết: `docs/data/native_rag_model.md` §7 bước 8.
- **Kiểm trên Gold thật (Đo):**
  - Nạp bảng 1,9 s, 261.902 dòng.
  - Ô đáp án của câu dev calc/ranking/false_premise: 146/146 tổ hợp công ty × chỉ tiêu × kỳ có trong bảng.
  - 5 tổ hợp cần chỉ tiêu ngoài danh sách: `OperatingExpenses`, `AccountsReceivableNetCurrent`, `InventoryNet`.
  - Spot-check đúng: NVIDIA FY2025 revenue 130,497 tỷ USD; Apple FY2024 391,035 tỷ USD.
  - Thêm `operating_expenses` (`OperatingExpenses`, dự phòng `OperatingCostsAndExpenses`; không lấy `CostsAndExpenses` vì gồm giá vốn, không lấy `NoninterestExpense` của ngân hàng), `accounts_receivable` (`AccountsReceivableNetCurrent`, dự phòng `ReceivablesNetCurrent`), `inventory` (`InventoryNet`). Chọn theo số công ty có mỗi concept trong 10-K (498 công ty): 120 + 22, 324 + 58, 296.
  - Dựng lại lớp 1: audit 0 FAIL, 1 WARN như cũ. Độ phủ: accounts_receivable 387 công ty, inventory 302, operating_expenses 145. Ô đáp án dev: 157/157; số của 5 câu dùng chỉ tiêu mới khớp đáp án.
- **Chạy thử bằng model thật, chưa có native** (10 câu dev, danh bạ công ty tạm từ bộ câu hỏi): 6 câu ranking/so sánh/calc/numeric/false_premise trả lời đúng; một câu 8-K đúng là không có passage số liệu; một câu nhận nhầm Discovery thành Disney do danh bạ tạm. Một câu false_premise thiếu số năm trước để bác tiền đề; đã sửa: mỗi kỳ được hỏi kèm cùng kỳ năm trước. Một câu lũy kế 6 tháng: generator báo thiếu số, không lấy nhầm số quý.
- **Chưa có:** số lũy kế 6/9 tháng (4/13 câu numeric dev hỏi kiểu này) và số theo member.
- **Review độc lập, đã sửa:**
  - Prompt của query model bị đổi cả khi tắt metrics.
  - Số dư Q4 tài chính bị báo thiếu, dù có dòng instant cuối năm (gắn nhãn FY).
  - Hỏi theo dương lịch cả năm lẫn quý thì mất dòng FY.
  - Khi phải cắt dòng, công ty thứ hai có thể mất hết dòng; nay chia đều giới hạn 60 dòng cho các công ty.
- **Eval dev v2** (native và kết hợp, cùng server, cùng ngày): chờ Qdrant 500 công ty và Kaggle.

## 9. Lộ trình và tài nguyên

### 9.1 Các bước

| Bước | Việc | Cần LLM | Kết quả bàn giao | Điều kiện qua bước |
|---|---|---|---|---|
| 0 | Bộ eval đồ thị (8.4); chạy native làm mốc | Writer | Câu dev/test, mốc native | Đáp án kiểm bằng code |
| 1 | Lớp 1 + bảng `company_metrics` + kiểm khớp | Không | Gold lớp 1, Neo4j | `layer1_consistency` 0 FAIL |
| 2 | Bộ định tuyến, công cụ XBRL, Cypher mẫu, trả lời | Query model sẵn có | So native / kết hợp trên dev | Kết hợp tốt hơn native ở các loại yếu, không kém ở loại mạnh |
| 3 | Danh mục rủi ro; prompt lớp 2; pilot 5 công ty; chấm 300–500 cạnh | Có | Bộ chuẩn cạnh, precision/recall | precision ≥ 0,90 |
| 4 | Lát 50 công ty (bán dẫn, phần cứng, ngân hàng); hợp nhất thực thể | Có | Đồ thị 50 công ty, eval câu quan hệ | gộp nhầm ≤ 0,02 |
| 5 | 500 công ty (nếu đủ tài nguyên); lớp 3 | Có | Đồ thị đầy đủ | |
| 6 | Chạy test một lần; báo cáo | Generator, judge | Con số chính thức | |

Trạng thái (16/12/2026): bước 1 xong (§4.4); bước 2 có công cụ chỉ tiêu (§8.6) và truy xuất lớp 1 (code xong); bước 0: bộ đồ thị `evals/sets/v2/graph` đã chốt (120 task lấy mẫu trên Gold 500 công ty trong 26 s, 117 câu sau 3 SKIP, 47 dev / 70 test, check 0 lỗi), chưa chạy mốc native.

Mốc sàn cấu hình graph trên dev (`--no-text --no-llm`, đọc câu hỏi bằng luật, run `20261216-080551_graph_nollm_dev`): `context.answer_items` 0,346 en / 0,304 vi. Câu về một công ty (kiểm toán, đổi kiểm toán, sàn, segment, năm đầu/cuối báo cáo) đạt 1,0; câu nhóm, xếp hạng, chỉ tiêu theo năm đạt 0 vì luật không đọc được chỉ tiêu và điều kiện nhóm (`query.metric` 0): cần query model.

Lỗi quy tắc lớp 1 thấy khi viết bộ đồ thị (chưa sửa, 2 task SKIP): `revenue` của ngân hàng lấy `RevenueFromContractWithCustomer*` (phần phí, Regions FY2020 84 tr USD); member được coi là có báo cáo chỉ nhờ một dòng giá trị 0 (NRG Vivint FY2022).

Bước 0–2 làm được ngay, không cần quota mới. Chúng nhắm vào các loại câu yếu nhất, nên là phần nhiều khả năng mang lại kết quả rõ nhất.

### 9.2 Tài nguyên LLM cho lớp 2 (Dự kiến)

| Cách chạy | Lõi 500 công ty (296k chunk) | 50 công ty (~30k chunk) | 5 công ty (2.751 chunk, Đo) |
|---|---|---|---|
| Gói miễn phí hiện tại (~1 tr token/ngày/model) | Không khả thi (hàng năm) | ~1,5 tháng (tắt suy luận) | ~4 ngày tắt suy luận; ~14 ngày nếu bật như pilot |
| Kaggle 2×T4, vLLM, model ~8B lượng tử hóa, không suy luận (giả định ~500 token ra/s gộp lô; chưa đo) | ~75–90 giờ GPU, ~3 tuần quota Kaggle (30 h/tuần) | ~8–10 giờ | ~1 giờ |
| API trả phí giá rẻ (giả định 0,1–0,5 USD/tr token) | ~50–200 USD | ~5–20 USD | < 2 USD |

Đề xuất: pilot 5 công ty bằng gói miễn phí hoặc Kaggle, đo throughput thật, rồi quyết định có chạy lát 50 công ty hay 500 công ty.

## 10. Rủi ro

| Rủi ro | Ảnh hưởng | Cách giảm |
|---|---|---|
| XBRL ẩn danh khách hàng và thương vụ | Lớp 1 không trả lời được "ai là khách hàng của X" | Lớp 2 đọc business/8-K; ghép với tỉ trọng doanh thu từ XBRL |
| Chọn sai chỉ tiêu XBRL (Revenues hay RevenueFromContract…) hoặc lệch kỳ tài chính | ranking/calc sai | Bảng ánh xạ chỉ tiêu theo công ty; dùng lại `fiscal_year` của chunk và logic kỳ của đợt 4–5 |
| Precision lớp 2 thấp (pilot 0,68) | Câu quan hệ sai | Sửa schema (`OFFERS`), kiểm chứng bằng model khác, ngưỡng 0,90 trước khi mở rộng |
| Quota LLM | Lớp 2 chậm hoặc không xong | Làm bước 0–2 trước; lát 50 công ty |
| Bộ eval nhỏ (2–18 câu mỗi loại) | Kết luận theo loại dao động ±0,1–0,2 | Bộ đồ thị 120 câu; báo khoảng tin cậy; kết luận trên test |
| RAM homepc (15 GB) | Neo4j + Qdrant + eval cùng lúc | Neo4j ~2–3 GB theo ước tính 5.5; giới hạn heap |

## 11. Bảng điền khi chạy thật

Mỗi bảng trong mục 4–8 có cột "Thực tế" để trống. Khi chạy xong từng bước:
1. Điền số đo và run id.
2. Ghi lệch so với dự kiến và lý do.
3. Thêm mục "Lỗi gặp phải và cách khắc phục" và "Đã thử và loại bỏ", như mục 6–7 của `native_rag_results.md`.
