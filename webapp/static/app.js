// Frontend cho Comment Evaluation — tông xanh/trắng
const $ = (s) => document.querySelector(s);

const form       = $("#predict-form");
const btn        = $("#btn-evaluate");
const resultBox  = $("#result");
const errorBox   = $("#error");

const ui = {
  model:      $("#r-model"),
  comment:    $("#r-comment"),
  label:      $("#r-label"),
  confidence: $("#r-confidence"),
  accuracy:   $("#r-accuracy"),
  rows: {
    Negative: document.querySelector('.proba-row[data-cls="Negative"]'),
    Neutral:  document.querySelector('.proba-row[data-cls="Neutral"]'),
    Positive: document.querySelector('.proba-row[data-cls="Positive"]'),
  },
};

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

function showError(msg) {
  errorBox.innerHTML = escapeHtml(msg);
  errorBox.classList.remove("hidden");
  resultBox.classList.add("hidden");
}
function showBertInstallError() {
  errorBox.innerHTML = `
    <b>BERT cần cài thêm thư viện.</b><br/>
    Mở terminal trong thư mục dự án rồi chạy <b>một</b> trong hai cách:<br/>
    <div class="install-box">
      <div class="install-line"><code>python install_bert.py</code>
        <button class="copy-btn" data-cmd="python install_bert.py">Copy</button></div>
      <div class="install-line"><code>pip install torch transformers</code>
        <button class="copy-btn" data-cmd="pip install torch transformers">Copy</button></div>
    </div>
    Khoảng 2–3 phút, ~500MB. Sau đó Ctrl+C để dừng server rồi chạy lại
    <code>python run_webapp.py</code>.
    <div class="install-hint">Trong khi chờ, bạn có thể dùng 4 mô hình còn lại (Logistic Regression, Naive Bayes, SVM, Random Forest) ngay bây giờ.</div>
  `;
  errorBox.classList.remove("hidden");
  resultBox.classList.add("hidden");
  errorBox.querySelectorAll(".copy-btn").forEach((b) => {
    b.addEventListener("click", () => {
      navigator.clipboard.writeText(b.dataset.cmd);
      const old = b.textContent;
      b.textContent = "✓ Copied";
      setTimeout(() => (b.textContent = old), 1500);
    });
  });
}
function clearError() {
  errorBox.classList.add("hidden");
  errorBox.innerHTML = "";
}

function renderResult(r) {
  clearError();
  ui.model.textContent      = r.model_label;
  ui.comment.textContent    = r.original_text;
  ui.label.textContent      = r.label;
  ui.label.style.background = r.color || "#64748b";
  ui.confidence.textContent = `${r.confidence.toFixed(2)}%`;
  ui.accuracy.textContent   = r.accuracy != null
    ? `${(r.accuracy * 100).toFixed(2)}%`
    : "—";

  for (const row of Object.values(ui.rows)) {
    row.querySelector(".proba-fill").style.width = "0";
  }
  requestAnimationFrame(() => {
    for (const [cls, row] of Object.entries(ui.rows)) {
      const v = r.probabilities[cls] ?? 0;
      row.querySelector(".proba-fill").style.width = `${v}%`;
      row.querySelector(".proba-val").textContent  = `${v.toFixed(1)}%`;
    }
  });

  resultBox.classList.remove("hidden");
  resultBox.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function predict(ev) {
  ev.preventDefault();
  const text  = $("#comment-input").value.trim();
  const model = $("#model-select").value;
  if (!text) {
    showError("Vui lòng nhập bình luận cần phân tích.");
    return;
  }
  btn.disabled    = true;
  btn.textContent = "Đang phân tích…";
  try {
    const res  = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, model }),
    });
    const data = await res.json();
    if (!res.ok) {
      // Nhận dạng lỗi thiếu torch/transformers để hiện UI hướng dẫn cài
      const msg = (data.error || "").toLowerCase();
      if (model === "bert" && (msg.includes("torch") || msg.includes("transformers"))) {
        showBertInstallError();
      } else {
        showError(data.error || `Lỗi máy chủ (${res.status}).`);
      }
    } else {
      renderResult(data);
    }
  } catch (err) {
    showError("Không kết nối được máy chủ: " + err.message);
  } finally {
    btn.disabled    = false;
    btn.textContent = "Evaluate";
  }
}

form.addEventListener("submit", predict);
$("#comment-input").addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") form.requestSubmit();
});

// Khi tải trang: kiểm tra BERT có sẵn sàng không; nếu không thì hiện badge
(async function checkBertOnLoad() {
  try {
    const r = await fetch("/api/bert-status").then((r) => r.json());
    const opt = document.querySelector('#model-select option[value="bert"]');
    if (opt && !r.ready) {
      opt.textContent = opt.textContent.replace(/· pretrained.*$/, "· cần cài torch");
    }
  } catch { /* im lặng */ }
})();
