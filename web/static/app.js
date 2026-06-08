const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => Array.from(document.querySelectorAll(selector));

const viewText = {
  dashboard: ["总览", "车位、车辆、收费与识别状态"],
  parking: ["出入场", "人工操作与识别稳定入场"],
  spaces: ["车位维护", "虚拟车位状态维护"],
  users: ["用户管理", "绑定车牌、充值余额、扣费流水"],
  portal: ["用户端", "查询车辆、余额和停车记录"],
};

function toast(message) {
  const box = $("#toast");
  box.textContent = message;
  box.classList.add("show");
  setTimeout(() => box.classList.remove("show"), 2400);
}

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `请求失败 ${res.status}`);
  }
  return res.json();
}

function formData(form) {
  return Object.fromEntries(new FormData(form).entries());
}

function currentRecognitionMode() {
  return $("#cameraAction")?.value || "entry";
}

function statusText(status) {
  return { free: "空闲", occupied: "占用", maintenance: "维护", active: "在场", finished: "已完成" }[status] || status;
}

function money(value) {
  return `￥${Number(value || 0).toFixed(2)}`;
}

function renderStats(stats) {
  $("#stats").innerHTML = [
    ["总车位", stats.total_spaces],
    ["空闲", stats.free],
    ["占用", stats.occupied],
    ["在场车辆", stats.active_vehicles],
    ["今日收入", money(stats.today_revenue)],
  ].map(([name, value]) => `<div class="stat"><span>${name}</span><strong>${value}</strong></div>`).join("");
}

function renderSpaces(spaces) {
  $("#spaceGrid").innerHTML = spaces.map((space) => `
    <div class="space-card ${space.status}">
      <strong>${space.code}</strong>
      <small>虚拟车位</small>
      <small>${statusText(space.status)} ${space.plate || ""}</small>
    </div>
  `).join("");
  $("#spaceList").innerHTML = spaces.map((space) => `
    <div class="space-row">
      <div>
        <strong>${space.code}</strong>
        <span>虚拟 · ${statusText(space.status)} ${space.plate || ""}</span>
      </div>
      <select data-space="${space.code}">
        <option value="free" ${space.status === "free" ? "selected" : ""}>空闲</option>
        <option value="occupied" ${space.status === "occupied" ? "selected" : ""}>占用</option>
        <option value="maintenance" ${space.status === "maintenance" ? "selected" : ""}>维护</option>
      </select>
    </div>
  `).join("");
  $$("[data-space]").forEach((select) => {
    select.addEventListener("change", async () => {
      await api(`/api/spaces/${select.dataset.space}`, {
        method: "PATCH",
        body: JSON.stringify({ status: select.value }),
      });
      toast("车位状态已更新");
      loadAll();
    });
  });
}

function renderRows() {
  return {
    active(records) {
      $("#activeRecords").innerHTML = records.map((r) => `
        <tr><td>${r.plate}</td><td>${r.space_code || ""}</td><td>${r.entry_time}</td><td>${r.source}</td></tr>
      `).join("");
    },
    today(records) {
      $("#todayRecords").innerHTML = records.map((r) => `
        <tr>
          <td>${r.plate}</td>
          <td>${r.minutes || 0} 分钟</td>
          <td>${money(r.fee)}</td>
          <td>${r.exit_time || ""}</td>
          <td><button class="danger table-action" data-delete-record="${r.id}">删除</button></td>
        </tr>
      `).join("");
      wireRecordDeleteButtons();
    },
    records(records) {
      $("#recordRows").innerHTML = records.map((r) => `
        <tr><td>${r.plate}</td><td>${r.space_code || ""}</td><td>${r.entry_time}</td><td>${r.exit_time || ""}</td><td>${money(r.fee)}</td><td>${statusText(r.status)}</td></tr>
      `).join("");
    },
    users(users) {
      $("#userRows").innerHTML = users.map((u) => `
        <tr><td>${u.id}</td><td>${u.name}</td><td>${u.phone || ""}</td><td>${money(u.balance)}</td><td>${u.created_at}</td></tr>
      `).join("");
    },
  };
}

function syncCameraLabels() {
  const action = currentRecognitionMode();
  const title = action === "entry" ? "入口摄像头" : "出口摄像头";
  const label = action === "entry" ? "入场" : "出场";
  $("#cameraTitle").textContent = title;
  $("#cameraHint").textContent = `当前识别状态：${label}`;
  $("#modeBadge").textContent = label;
  $("#modeBadge").classList.toggle("entry", action === "entry");
  $("#modeBadge").classList.toggle("exit", action === "exit");
}

function cameraUrl() {
  const camera = $("#cameraIndex")?.value || "1";
  const action = currentRecognitionMode();
  const name = action === "entry" ? "入口摄像头" : "出口摄像头";
  return `/video_feed?camera=${encodeURIComponent(camera)}&action=${encodeURIComponent(action)}&camera_name=${encodeURIComponent(name)}&imgsz=640&conf=0.35&green_preprocess=green&t=${Date.now()}`;
}

let cameraRestartTimer = null;

function scheduleCameraRestart() {
  if (cameraRestartTimer) return;
  cameraRestartTimer = window.setTimeout(() => {
    cameraRestartTimer = null;
    startCameraFeed();
  }, 1200);
}

function startCameraFeed() {
  syncCameraLabels();
  const img = $("#cameraFeed");
  if (!img) return;
  if (cameraRestartTimer) {
    window.clearTimeout(cameraRestartTimer);
    cameraRestartTimer = null;
  }
  img.onerror = scheduleCameraRestart;
  img.removeAttribute("src");
  window.setTimeout(() => {
    img.src = cameraUrl();
    window.setTimeout(() => {
      if (img.src && img.naturalWidth === 0) {
        scheduleCameraRestart();
      }
    }, 6000);
  }, 150);
}

async function loadRecognitionMode() {
  const result = await api("/api/recognition/mode");
  if ($("#cameraAction") && ["entry", "exit"].includes(result.mode)) {
    $("#cameraAction").value = result.mode;
  }
  syncCameraLabels();
}

async function applyRecognitionMode() {
  const mode = currentRecognitionMode();
  await api("/api/recognition/mode", {
    method: "PATCH",
    body: JSON.stringify({ mode }),
  });
  startCameraFeed();
  toast(`识别状态已切换为${mode === "entry" ? "入场" : "出场"}`);
}

async function loadAll() {
  const data = await api("/api/dashboard");
  renderStats(data.stats);
  renderSpaces(data.spaces);
  renderRows().active(data.active);
  renderRows().today(data.finished_today);
  renderRows().records(await api("/api/records"));
  renderRows().users(await api("/api/users"));
}

function switchView(name) {
  $$(".nav").forEach((btn) => btn.classList.toggle("active", btn.dataset.view === name));
  $$(".view").forEach((view) => view.classList.toggle("active", view.id === name));
  $("#viewTitle").textContent = viewText[name][0];
  $("#viewHint").textContent = viewText[name][1];
}

function wireRecordDeleteButtons() {
  $$("[data-delete-record]").forEach((btn) => {
    if (btn.dataset.wired === "1") return;
    btn.dataset.wired = "1";
    btn.addEventListener("click", async () => {
      if (!confirm("确认删除这条停车记录？此操作只用于清理测试期间的无效历史数据。")) return;
      await api(`/api/records/${btn.dataset.deleteRecord}`, { method: "DELETE" });
      toast("停车记录已删除");
      await loadAll();
      const plate = $("#portalPlate")?.value.trim();
      if (plate) {
        $("#portalBtn").click();
      }
    });
  });
}

function wireForms() {
  $$(".nav").forEach((btn) => btn.addEventListener("click", () => switchView(btn.dataset.view)));
  $("#refreshBtn").addEventListener("click", loadAll);
  $("#clearBtn").addEventListener("click", async () => {
    if (!confirm("确认一键清场？所有在场车辆将结算出场，车位会恢复为空闲。")) return;
    const result = await api("/api/parking/clear", { method: "POST", body: "{}" });
    toast(`已清场 ${result.cleared} 辆车`);
    loadAll();
  });
  $("#entryForm").addEventListener("submit", async (event) => {
    event.preventDefault();
    const data = formData(event.currentTarget);
    await api("/api/parking/entry", { method: "POST", body: JSON.stringify(data) });
    toast("已入场");
    event.currentTarget.reset();
    loadAll();
  });
  $("#exitForm").addEventListener("submit", async (event) => {
    event.preventDefault();
    await api("/api/parking/exit", { method: "POST", body: JSON.stringify(formData(event.currentTarget)) });
    toast("已出场并结算");
    event.currentTarget.reset();
    loadAll();
  });
  $("#userForm").addEventListener("submit", async (event) => {
    event.preventDefault();
    const data = formData(event.currentTarget);
    data.balance = Number(data.balance || 0);
    await api("/api/users", { method: "POST", body: JSON.stringify(data) });
    toast("用户已创建");
    event.currentTarget.reset();
    loadAll();
  });
  $("#rechargeForm").addEventListener("submit", async (event) => {
    event.preventDefault();
    const data = formData(event.currentTarget);
    data.user_id = Number(data.user_id);
    data.amount = Number(data.amount);
    await api("/api/users/recharge", { method: "POST", body: JSON.stringify(data) });
    toast("充值成功");
    event.currentTarget.reset();
    loadAll();
  });
  $("#cameraApply").addEventListener("click", () => {
    applyRecognitionMode().catch((err) => toast(err.message));
  });
  $("#cameraAction").addEventListener("change", syncCameraLabels);
  $("#portalBtn").addEventListener("click", async () => {
    const plate = $("#portalPlate").value.trim();
    if (!plate) return;
    const data = await api(`/api/user-portal/${encodeURIComponent(plate)}`);
    const v = data.vehicle;
    $("#portalInfo").textContent = v ? `${v.plate} · ${v.name || "未绑定用户"} · 余额 ${money(v.balance)}` : "未找到绑定车辆";
    $("#portalRows").innerHTML = data.records.map((r) => `
      <tr>
        <td>${r.plate}</td>
        <td>${r.entry_time}</td>
        <td>${r.exit_time || ""}</td>
        <td>${r.minutes || ""}</td>
        <td>${money(r.fee)}</td>
        <td>${statusText(r.status)}</td>
        <td>${r.status === "finished" ? `<button class="danger table-action" data-delete-record="${r.id}">删除</button>` : ""}</td>
      </tr>
    `).join("");
    wireRecordDeleteButtons();
  });
}

async function initPage() {
  wireForms();
  syncCameraLabels();
  try {
    await loadAll();
  } catch (err) {
    toast(err.message);
  }
  try {
    await loadRecognitionMode();
  } catch {
    syncCameraLabels();
  }
  window.setTimeout(startCameraFeed, 800);
  setInterval(() => {
    loadAll().catch(() => {});
  }, 3000);
}

initPage();
