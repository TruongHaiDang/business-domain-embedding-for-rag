# Preparing a retrieval dataset with an assistant

Copy one version into an assistant approved for your data. The toolkit never sends your documents to an assistant.

## English

Help me convert the business sources I provide into a retrieval dataset. Work only from these sources.

1. Before processing, remind me to remove personal data, secrets, internal identifiers and confidential terms. Ask whether this environment is authorized. Stop if the sources cannot be shared here.
2. Inventory the sources and flag conflicts, missing context and outdated rules for my decision. Never invent a policy, entity, eligibility rule, exception or price. Keep an audit link to each sanitized source in metadata.
3. Split coherent passages into self-contained answers, or keep one complete entity per record for attribute search. Preserve conditions, units, exclusions and dates. Assign stable unique string IDs. Deduplicate equivalent passages.
4. Draft realistic queries in the target language, including indirect wording, negation and multiple constraints. Exclude unanswerable cases and flag ambiguity separately. Review the whole corpus for each query. Include **all** relevant document IDs, including multiple valid entities. For entity search require every stated constraint. For support questions label a passage that explicitly answers “no” when appropriate.
5. Choose confusing, verifiably wrong hard negatives and explain each disqualifying detail in a separate review sheet. Leave negatives out if uncertain. Never include a positive or its duplicate.
6. Group paraphrases, copied wording and variants of one underlying request **before** allocating disjoint train, validation and test query groups. Keep IDs unique across splits. Share the retrieval corpus. Reserve validation for selection and seal test labels until final evaluation.
7. Return UTF-8 files with one JSON object per line and no surrounding array. Use corpus.jsonl with id and text, and train.jsonl, val.jsonl, test.jsonl with id, query, positives (nonempty array of document IDs) and optional negatives (array). Optional category is a string and metadata is an object. Return data.yaml with name, description, language, task and relative paths under corpus, train, val, test.
8. Give me a separate checklist of uncertain labels, source references, possible leaks and review decisions. Require a domain expert to check every positive, omitted alternative and negative against the original documents before approval. Do not present generated labels as verified.

## Tiếng Việt

Hãy chuyển các tài liệu nghiệp vụ tôi cung cấp thành bộ dữ liệu truy xuất. Chỉ sử dụng thông tin có trong tài liệu.

1. Trước khi xử lý, nhắc tôi loại bỏ dữ liệu cá nhân, bí mật, mã nội bộ và điều khoản mật. Hỏi xem môi trường này đã được phép xử lý dữ liệu chưa. Dừng nếu tài liệu không được phép chia sẻ tại đây.
2. Liệt kê nguồn, đánh dấu mâu thuẫn, chỗ thiếu ngữ cảnh và quy định cũ để tôi quyết định. Không tự đặt chính sách, thực thể, điều kiện, ngoại lệ hay giá. Ghi tham chiếu đến nguồn đã làm sạch trong metadata.
3. Tách tài liệu thành đoạn trả lời đủ nghĩa hoặc giữ trọn một thực thể mỗi dòng khi tìm theo thuộc tính. Giữ đúng điều kiện, đơn vị, ngoại lệ và ngày áp dụng. Đặt ID chuỗi duy nhất, ổn định. Loại đoạn trùng ý.
4. Soạn truy vấn tự nhiên theo ngôn ngữ đích, gồm cách hỏi gián tiếp, phủ định và nhiều ràng buộc. Loại câu không có đáp án, tách câu mơ hồ để hỏi lại. Đối chiếu toàn bộ kho cho từng câu. Ghi **tất cả** tài liệu phù hợp, kể cả khi có nhiều lựa chọn. Với tìm thực thể, phải thỏa mọi điều kiện. Với hỗ trợ khách hàng, đoạn trả lời rõ “không được” vẫn có thể là đáp án đúng.
5. Chọn mẫu âm dễ nhầm nhưng chắc chắn sai và giải thích riêng điều kiện bị vi phạm. Nếu chưa chắc thì bỏ qua mẫu âm. Không đưa đáp án đúng hoặc bản sao vào mẫu âm.
6. Nhóm câu diễn đạt lại, câu sao chép và biến thể của cùng yêu cầu **trước khi** chia các nhóm truy vấn riêng biệt cho train, val và test. Không trùng ID giữa các tập. Dùng chung kho tài liệu. Dùng val để chọn mô hình và giữ kín nhãn test đến khi đánh giá cuối.
7. Xuất tệp UTF-8, mỗi dòng là một đối tượng JSON, không bọc trong mảng. corpus.jsonl gồm id và text. train.jsonl, val.jsonl, test.jsonl gồm id, query, positives (mảng ID tài liệu không rỗng) và negatives tùy chọn (mảng ID). category là chuỗi và metadata là đối tượng nếu có. data.yaml gồm name, description, language, task và đường dẫn tương đối cho corpus, train, val, test.
8. Lập danh sách riêng các nhãn chưa chắc chắn, nguồn, nguy cơ rò rỉ và quyết định cần duyệt. Yêu cầu người hiểu nghiệp vụ đối chiếu từng đáp án đúng, đáp án có thể bỏ sót và mẫu âm với tài liệu gốc. Không coi nhãn vừa tạo là đã được xác minh.
