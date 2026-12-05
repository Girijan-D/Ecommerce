const COLOR_HEX = {
  Black: "#1f2937",
  White: "#9ca3af",
  Navy: "#1e3a8a",
  Beige: "#b49a78",
  Olive: "#4d5e3c",
  Burgundy: "#7f1d1d",
  Grey: "#6b7280",
  Cream: "#a89f91",
  Terracotta: "#b45309",
  Charcoal: "#374151",
  Cobalt: "#1d4ed8",
  "Off-White": "#9ca3af",
  Slate: "#475569",
  Sage: "#6b8e78",
  Teal: "#0f766e",
  Ivory: "#a8a29e",
  Camel: "#a16207",
  Mustard: "#ca8a04",
  Rust: "#9a3412",
  Khaki: "#857f5d",
  "Forest Green": "#14532d",
  "Denim Blue": "#2563eb",
};

const CATEGORIES = [
  "All",
  "Tops",
  "Bottoms",
  "Outerwear",
  "Dresses & Jumpsuits",
  "Footwear",
  "Accessories",
];

const state = {
  users: [],
  currentUserId: "USR-0001",
  category: "All",
  searchQuery: "",
  maxPrice: "",
  inStockOnly: false,
  showDebug: false,
  sessionId: null,
  bag: [],
  products: [],
};

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function getSwatchColor(colorName) {
  return COLOR_HEX[colorName] || "#57534e";
}

function updateBagUI() {
  document.getElementById("bag-count").textContent = String(state.bag.length);
  const bagItems = document.getElementById("bag-items");
  const total = state.bag.reduce((sum, item) => sum + Number(item.price), 0);
  document.getElementById("bag-total").textContent = `$${total.toFixed(2)}`;

  if (!state.bag.length) {
    bagItems.innerHTML = `<p class="muted">Your shopping bag is empty. Add items from the storefront or assistant.</p>`;
    return;
  }

  bagItems.innerHTML = state.bag
    .map(
      (item, idx) => `
      <div class="bag-row">
        <div>
          <strong>${escapeHtml(item.title)}</strong>
          <div class="muted">${escapeHtml(item.product_id)} • $${Number(item.price).toFixed(2)}</div>
        </div>
        <button class="ghost-btn" type="button" onclick="removeFromBag(${idx})">Remove</button>
      </div>`
    )
    .join("");
}

window.removeFromBag = function (idx) {
  state.bag.splice(idx, 1);
  updateBagUI();
};

function addToBag(product) {
  if (!product.in_stock) {
    return;
  }
  state.bag.push(product);
  updateBagUI();
}

function renderPersonaBanner() {
  const banner = document.getElementById("persona-banner");
  if (state.currentUserId === "GUEST") {
    banner.innerHTML = `
      <div>
        <strong>Guest Visitor</strong> <span class="badge badge-accent">Cold-Start Mode</span>
        <span class="muted">No interaction history — recommendations rely on conversational intent &amp; trending diversity.</span>
      </div>
      <div class="muted">Privacy: Zero PII / Zero sensitive attributes</div>`;
    return;
  }

  const user = state.users.find((u) => u.user_id === state.currentUserId);
  if (!user) return;

  const badge = user.is_cold_start
    ? `<span class="badge badge-accent">Cold-Start User (0 interactions)</span>`
    : `<span class="badge badge-info">Returning User (${user.interaction_count} interactions)</span>`;

  banner.innerHTML = `
    <div>
      <strong>${escapeHtml(user.user_id)}</strong> ${badge}
      <span class="muted">Styles: <strong>${escapeHtml(user.preferred_styles.join(", "))}</strong> • Budget: <strong>${escapeHtml(user.budget_tier)}</strong> • Sizes: ${escapeHtml(user.preferred_size_apparel)} / ${escapeHtml(user.preferred_size_footwear)}</span>
    </div>
    <div class="muted">Categories: ${escapeHtml(user.preferred_categories.join(", "))}</div>`;
}

function renderCategories() {
  const container = document.getElementById("category-tabs");
  container.innerHTML = CATEGORIES.map(
    (cat) => `
      <button type="button" class="cat-tab ${state.category === cat ? "active" : ""}" data-cat="${escapeHtml(cat)}">
        ${escapeHtml(cat)}
      </button>`
  ).join("");

  container.querySelectorAll(".cat-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.category = btn.getAttribute("data-cat");
      renderCategories();
      loadRecommendations();
    });
  });
}

function renderProducts(products) {
  state.products = products;
  const grid = document.getElementById("product-grid");
  if (!products.length) {
    grid.innerHTML = `<div class="product-card"><strong>No matching products found.</strong><p class="muted">Try clearing a filter or raising your budget cap.</p></div>`;
    return;
  }

  grid.innerHTML = products
    .map((p) => {
      const stockBadge = p.in_stock
        ? `<span class="badge badge-success">In Stock (${p.stock_count})</span>`
        : `<span class="badge badge-danger">Out of Stock</span>`;
      const newBadge = p.is_new_arrival
        ? `<span class="badge badge-accent">New Arrival</span>`
        : "";
      const reasonsHtml = (p.reasons || [])
        .map((r) => `<li>${escapeHtml(r)}</li>`)
        .join("");
      const debugHtml = state.showDebug
        ? `<div class="debug-scores">Hybrid: ${p.score} | CB: ${p.content_score} | CF: ${p.cf_score} | &alpha;=${p.alpha_used}</div>`
        : "";

      const actionBtn = p.in_stock
        ? `<button type="button" class="primary-btn" data-action="bag" data-pid="${escapeHtml(p.product_id)}">Add to Bag</button>`
        : `<button type="button" class="ghost-btn" data-action="alt" data-pid="${escapeHtml(p.product_id)}">Find Alternatives</button>`;

      return `
        <article class="product-card">
          <div class="card-swatch" style="background: linear-gradient(135deg, ${getSwatchColor(p.color)}, #1c1a17);">
            <span>${escapeHtml(p.brand)} • ${escapeHtml(p.color)}</span>
            <span>${escapeHtml(p.product_id)}</span>
          </div>
          <div>
            <h3 class="card-title">${escapeHtml(p.title)}</h3>
            <div class="card-meta">${escapeHtml(p.category)} / ${escapeHtml(p.subcategory)} • ${escapeHtml(p.occasion)}</div>
          </div>
          <div class="card-price-row">
            <span class="price">$${Number(p.price).toFixed(2)}</span>
            <div>${stockBadge} ${newBadge}</div>
          </div>
          <div class="card-meta">Sizes: <strong>${escapeHtml(p.sizes_available)}</strong> • Rating: ${p.rating_count > 0 ? `${p.rating_avg}/5 (${p.rating_count})` : "New"}</div>
          <div class="reasons-box">
            <strong>Why recommended</strong>
            <ul>${reasonsHtml}</ul>
          </div>
          ${debugHtml}
          <div class="card-actions">
            ${actionBtn}
            <button type="button" class="ghost-btn" data-action="pair" data-pid="${escapeHtml(p.product_id)}">Pair Outfit</button>
          </div>
        </article>`;
    })
    .join("");

  grid.querySelectorAll("button[data-action]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const pid = btn.getAttribute("data-pid");
      const action = btn.getAttribute("data-action");
      const product = state.products.find((item) => item.product_id === pid);
      if (!product) return;

      if (action === "bag") {
        addToBag(product);
      } else if (action === "alt") {
        sendChatMessage(`Is ${pid} in stock? Find alternatives.`);
      } else if (action === "pair") {
        sendChatMessage(`What top, outerwear, or footwear pairs well with ${pid}?`);
      }
    });
  });
}

async function loadHealthAndUsers() {
  const [healthRes, usersRes] = await Promise.all([
    fetch("/api/health").then((r) => r.json()),
    fetch("/api/users").then((r) => r.json()),
  ]);

  const badge = document.getElementById("provider-badge");
  badge.textContent = `Agent: ${healthRes.provider} (${healthRes.prompt_version})`;
  badge.className = `badge ${healthRes.provider === "local_fallback" ? "badge-accent" : "badge-success"}`;

  state.users = usersRes.users;
  const select = document.getElementById("persona-select");
  select.innerHTML =
    `<option value="GUEST">GUEST • Anonymous Visitor (Cold-Start)</option>` +
    state.users
      .map((u) => `<option value="${escapeHtml(u.user_id)}">${escapeHtml(u.label)}</option>`)
      .join("");
  select.value = state.currentUserId;
  renderPersonaBanner();
}

async function loadRecommendations() {
  const params = new URLSearchParams({
    user_id: state.currentUserId,
    top_k: "12",
    in_stock_only: String(state.inStockOnly),
  });
  if (state.category !== "All") params.set("category", state.category);
  if (state.searchQuery.trim()) params.set("query", state.searchQuery.trim());
  if (state.maxPrice) params.set("max_price", state.maxPrice);

  const data = await fetch(`/api/recommend?${params.toString()}`).then((r) => r.json());
  renderProducts(data.products || []);
}

function appendMessageElement(role, content, meta = null) {
  const container = document.getElementById("chat-messages");
  const wrapper = document.createElement("div");
  wrapper.className = `msg ${role === "user" ? "msg-user" : "msg-assistant"}`;

  if (role === "user") {
    wrapper.textContent = content;
    container.appendChild(wrapper);
    container.scrollTop = container.scrollHeight;
    return;
  }

  let html = `<div class="msg-text">${escapeHtml(content)}</div>`;

  if (meta && meta.products && meta.products.length) {
    html += `<div class="inline-cards">`;
    for (const p of meta.products) {
      const stockBadge = p.in_stock
        ? `<span class="badge badge-success">In Stock (${p.stock_count})</span>`
        : `<span class="badge badge-danger">Out of Stock</span>`;
      const reason = (p.reasons && p.reasons[0]) || `${p.primary_style} • ${p.occasion}`;
      html += `
        <div class="inline-card">
          <div class="inline-card-top">
            <div>
              <strong>${escapeHtml(p.title)}</strong>
              <div class="muted">${escapeHtml(p.product_id)} • ${escapeHtml(p.subcategory)} • Sizes: ${escapeHtml(p.sizes_available)}</div>
            </div>
            <strong>$${Number(p.price).toFixed(2)}</strong>
          </div>
          <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap;">
            ${stockBadge}
            <span class="muted" style="flex:1;">${escapeHtml(reason)}</span>
            ${
              p.in_stock
                ? `<button type="button" class="primary-btn inline-bag-btn" data-pid="${escapeHtml(p.product_id)}">+ Bag</button>`
                : ""
            }
          </div>
        </div>`;
    }
    html += `</div>`;
  }

  if (meta && ((meta.tool_trace && meta.tool_trace.length) || meta.guardrail_triggered)) {
    const traceSummary = meta.guardrail_triggered
      ? `Guardrail triggered: ${meta.guardrail_triggered}`
      : `Tools: ${meta.tool_trace.map((t) => t.tool).join(" -> ")}`;
    html += `
      <details class="trace-details">
        <summary>${escapeHtml(traceSummary)} • Provider: ${escapeHtml(meta.provider_used)}</summary>
        <pre>${escapeHtml(JSON.stringify({ constraints: meta.constraints, tool_trace: meta.tool_trace }, null, 2))}</pre>
      </details>`;
  }

  wrapper.innerHTML = html;
  wrapper.querySelectorAll(".inline-bag-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const pid = btn.getAttribute("data-pid");
      const found = (meta.products || []).find((x) => x.product_id === pid);
      if (found) addToBag(found);
    });
  });

  container.appendChild(wrapper);
  container.scrollTop = container.scrollHeight;
}

function showWelcomeMessage() {
  const container = document.getElementById("chat-messages");
  container.innerHTML = "";
  appendMessageElement(
    "assistant",
    "Hi! I'm ShopGenius. Ask me for outfits by occasion, color, size, or budget, check if an item is in stock, or click a quick test prompt above."
  );
}

async function sendChatMessage(text) {
  const message = text.trim();
  if (!message) return;

  appendMessageElement("user", message);
  const sendBtn = document.getElementById("send-btn");
  sendBtn.disabled = true;

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        user_id: state.currentUserId,
        session_id: state.sessionId,
      }),
    });
    const data = await res.json();
    state.sessionId = data.session_id;
    appendMessageElement("assistant", data.reply, data);
  } catch (err) {
    appendMessageElement("assistant", `Error reaching ShopGenius API: ${err.message}`);
  } finally {
    sendBtn.disabled = false;
  }
}

async function resetConversation() {
  await fetch("/api/chat/reset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: state.sessionId, user_id: state.currentUserId }),
  });
  showWelcomeMessage();
}

function bindEvents() {
  document.getElementById("persona-select").addEventListener("change", (e) => {
    state.currentUserId = e.target.value;
    state.sessionId = null;
    renderPersonaBanner();
    loadRecommendations();
    showWelcomeMessage();
  });

  document.getElementById("search-input").addEventListener("input", (e) => {
    state.searchQuery = e.target.value;
    loadRecommendations();
  });

  document.getElementById("max-price-input").addEventListener("input", (e) => {
    state.maxPrice = e.target.value;
    loadRecommendations();
  });

  document.getElementById("in-stock-toggle").addEventListener("change", (e) => {
    state.inStockOnly = e.target.checked;
    loadRecommendations();
  });

  document.getElementById("debug-toggle").addEventListener("change", (e) => {
    state.showDebug = e.target.checked;
    renderProducts(state.products);
  });

  document.getElementById("chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const input = document.getElementById("chat-input");
    const val = input.value;
    input.value = "";
    sendChatMessage(val);
  });

  document.querySelectorAll(".prompt-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      sendChatMessage(chip.getAttribute("data-prompt"));
    });
  });

  document.getElementById("reset-chat-btn").addEventListener("click", resetConversation);

  const drawer = document.getElementById("bag-drawer");
  document.getElementById("bag-btn").addEventListener("click", () => drawer.classList.remove("hidden"));
  document.getElementById("close-bag-btn").addEventListener("click", () => drawer.classList.add("hidden"));
  document.getElementById("clear-bag-btn").addEventListener("click", () => {
    state.bag = [];
    updateBagUI();
  });
}

async function init() {
  bindEvents();
  renderCategories();
  updateBagUI();
  showWelcomeMessage();
  await loadHealthAndUsers();
  await loadRecommendations();
}

init();
