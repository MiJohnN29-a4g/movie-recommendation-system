const TMDB_IMG = "https://image.tmdb.org/t/p/w342";

// Tabs
const tabs = document.querySelectorAll(".tab");
const panels = {
  trending: document.getElementById("panel-trending"),
  cf: document.getElementById("panel-cf"),
  hybrid: document.getElementById("panel-hybrid"),
  content: document.getElementById("panel-content"),
};

tabs.forEach((btn) =>
  btn.addEventListener("click", () => {
    tabs.forEach((b) => {
      b.classList.remove("bg-indigo-600", "text-white");
      b.classList.add("border");
    });
    Object.values(panels).forEach((p) => p.classList.add("hidden"));
    btn.classList.add("bg-indigo-600", "text-white");
    btn.classList.remove("border");
    const key = btn.dataset.tab;
    panels[key].classList.remove("hidden");
  })
);

// Toast
function showToast(msg) {
  const toast = document.getElementById("toast");
  const span = document.getElementById("toast-msg");
  span.textContent = msg;
  toast.classList.remove("hidden");
  setTimeout(() => toast.classList.add("hidden"), 3500);
}

// fetch JSON (không dùng token nữa)
async function fetchJson(input, init = {}) {
  init.headers = init.headers || {};
  init.headers["Accept"] = "application/json";

  const res = await fetch(input, init);
  const ct = res.headers.get("content-type") || "";
  const isJson = ct.includes("application/json");
  const payload = isJson ? await res.json() : await res.text();

  if (!res.ok) {
    const msg = isJson ? (payload?.error || `HTTP ${res.status}`) : `HTTP ${res.status}`;
    return Promise.reject(new Error(msg));
  }
  return isJson ? payload : { ok: true };
}

function setLoading(targetId, isLoading) {
  const wrap = document.getElementById(targetId);
  if (isLoading) {
    wrap.innerHTML =
      "<div class='col-span-full flex justify-center py-6'><div class='animate-spin inline-block w-8 h-8 border-4 border-slate-300 border-t-indigo-600 rounded-full'></div></div>";
  }
}

function renderGrid(targetId, items) {
  const wrap = document.getElementById(targetId);
  wrap.innerHTML = "";
  const tpl = document.getElementById("card");
  if (!Array.isArray(items) || items.length === 0) {
    wrap.innerHTML =
      "<div class='col-span-full text-center text-slate-500'>Không có kết quả.</div>";
    return;
  }
  items.forEach((it) => {
    const node = tpl.content.cloneNode(true);
    const posterDiv = node.querySelector(".poster");
    const titleEl = node.querySelector(".title");
    const metaEl = node.querySelector(".meta");
    const extraEl = node.querySelector(".extra");

    titleEl.textContent = it.title || "(No title)";
    const year = it.year ? ` • ${it.year}` : "";
    metaEl.textContent = `${it.genres || ""}${year}`;

    const posterUrl =
      it.poster_url || (it.poster_path ? TMDB_IMG + it.poster_path : null);
    if (posterUrl) {
      posterDiv.textContent = "";
      posterDiv.innerHTML = `<img src="${posterUrl}" alt="" class="w-full h-full object-cover" loading="lazy">`;
    }

    // --- phần thêm thông tin (CF + độ tương đồng) ---
    const parts = [];

    // điểm CF (nếu có, bên CF & Hybrid)
    if (typeof it.predicted_rating === "number") {
      parts.push(`Pred: ${it.predicted_rating.toFixed(2)}`);
    }

    // độ tương đồng nội dung: ưu tiên content_similarity, fallback similarity
    let simValue = null;
    if (typeof it.content_similarity === "number") {
      simValue = it.content_similarity;
    } else if (typeof it.similarity === "number") {
      simValue = it.similarity;
    }
    if (simValue !== null) {
      parts.push(`Độ tương đồng: ${simValue.toFixed(2)}`);
    }

    extraEl.textContent = parts.join(" • ");
    // ------------------------------------------

    wrap.appendChild(node);
  });
}

// ==== API helpers ====
const API = {
  trending: () => fetchJson("/api/recommend/trending"),

  // CF: truyền user_id qua query
  cf: (userId, n, max) =>
    fetchJson(
      `/api/recommend/user/me?user_id=${encodeURIComponent(
        userId
      )}&n=${n}&max_candidates=${max}`
    ),

  // Hybrid: cũng truyền user_id
  hybrid: (userId, title, n, k) =>
    fetchJson(
      `/api/recommend/hybrid?user_id=${encodeURIComponent(
        userId
      )}&title=${encodeURIComponent(title)}&n=${n}&top_k=${k}`
    ),

  // Content-Based: chỉ cần tiêu đề phim
  contentBased: (title, n) =>
    fetchJson(
      `/api/recommend/similar?title=${encodeURIComponent(title)}&n=${n}`
    ),
};

// Initial: load trending
(async function () {
  try {
    setLoading("trending-grid", true);
    const data = await API.trending();
    renderGrid("trending-grid", data);
  } catch (e) {
    console.error(e);
    showToast(e.message);
  }
})();

// CF
document.getElementById("btnCF").addEventListener("click", async () => {
  const userId = document.getElementById("cf-user-id").value.trim();
  const n = Number(document.getElementById("cf-n").value || 12);
  const max = Number(document.getElementById("cf-max").value || 1000);

  if (!userId) {
    showToast("Vui lòng nhập User ID");
    return;
  }

  setLoading("cf-grid", true);
  try {
    const data = await API.cf(userId, n, max);
    renderGrid("cf-grid", data);
  } catch (e) {
    console.error(e);
    showToast(e.message);
  }
});

// Hybrid
document.getElementById("btnHybrid").addEventListener("click", async () => {
  const userId = document.getElementById("hy-user-id").value.trim();
  const title = document.getElementById("hy-title").value.trim();
  const n = Number(document.getElementById("hy-n").value || 12);
  const k = Number(document.getElementById("hy-k").value || 50);

  if (!userId) {
    showToast("Vui lòng nhập User ID");
    return;
  }
  if (!title) {
    showToast("Vui lòng nhập tiêu đề phim");
    return;
  }

  setLoading("hy-grid", true);
  try {
    const data = await API.hybrid(userId, title, n, k);
    renderGrid("hy-grid", data);
  } catch (e) {
    console.error(e);
    showToast(e.message);
  }
});

// Content-Based
document.getElementById("btnCB").addEventListener("click", async () => {
  const title = document.getElementById("cb-title").value.trim();
  const n = Number(document.getElementById("cb-n").value || 12);

  if (!title) {
    showToast("Vui lòng nhập tiêu đề phim");
    return;
  }

  setLoading("cb-grid", true);
  try {
    const data = await API.contentBased(title, n);
    renderGrid("cb-grid", data);
  } catch (e) {
    console.error(e);
    showToast(e.message);
  }
});
