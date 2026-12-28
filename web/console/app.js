(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  function ensureSelectionControls() {
    const legacy = $("mode");
    if (!$("execution-mode") && legacy) {
      legacy.id = "execution-mode";
      legacy.innerHTML = '<option value="shadow">影子模式（只看虚拟机械臂）</option><option value="hardware">真机模式（控制真实机械臂）</option>';
      const label = legacy.closest("label");
      if (label) {
        label.firstChild.textContent = "控制模式";
        const inputLabel = document.createElement("label");
        inputLabel.innerHTML = '控制方式<select id="input-adapter"><option value="web">网页摇杆</option><option value="pi05">模型推理</option><option value="pico">PICO 4 Ultra 手柄遥控</option></select>';
        label.parentElement?.insertBefore(inputLabel, label.nextSibling);
      }
    }
    const diagnostics = document.querySelector(".diagnostics");
    if (diagnostics && !$("observed-source")) {
      diagnostics.insertAdjacentHTML("beforeend", '<div><span>反馈来源</span><strong id="observed-source">--</strong></div><div><span>关节目标误差</span><strong id="joint-target-error">--</strong></div>');
    }
  }
  ensureSelectionControls();
  $("reanchor")?.remove();
  document.querySelector(".keyboard-map small")?.replaceChildren("连接时会以机械臂当前位置作为起点，摇杆输入直接显示为绝对 TCP 目标。");
  const sensitivity = $("scale");
  if (sensitivity) {
    sensitivity.value = "0.2";
    $("scale-value")?.replaceChildren("20%");
  }
  document.querySelector(".diagnostics-panel h2")?.replaceChildren("运动诊断");
  const gripperLabel = document.querySelector(".gripper-card .section-label");
  if (gripperLabel) gripperLabel.textContent = "DISCRETE ACTION";
  document.getElementById("gripper-result")?.remove();
  document.querySelector(".intent-readout span")?.replaceChildren("当前摇杆输入");
  const keys = new Set(["KeyW", "KeyS", "KeyQ", "KeyE", "KeyR", "KeyF", "KeyA", "KeyD"]);
  const clientId = (() => {
    const key = "nero.console.client.v2";
    let value = sessionStorage.getItem(key);
    if (!value) {
      value = crypto.randomUUID?.() || `client-${Date.now()}-${Math.random().toString(16).slice(2)}`;
      sessionStorage.setItem(key, value);
    }
    return value;
  })();

  const state = {
    pi05StartupError: null,
    status: null,
    osc: null,
    broker: null,
    action: null,
    latestSequence: 0,
    requestGeneration: 0,
    refreshBusy: false,
    intentBusy: false,
    intentMoving: false,
    intentSequence: 0,
    intentGesture: 0,
    heartbeatBusy: false,
    heartbeatFailures: 0,
    oscSequence: 0,
    xy: [0, 0],
    right: [0, 0],
    rightMode: "zy",
    webAdapterActive: false,
    webAdapterSessionId: null,
    webBinding: null,
    webAdapterEpoch: null,
    connecting: false,
    outputModeBusy: false,
    picoMappingDraft: null,
    picoMappingOverride: null,
    picoMappingBusy: false,
    picoMappingInvalid: false,
    picoMappingStatus: "",
    picoRefreshBusy: false,
    picoRefreshSequence: 0,
    resetPendingUntil: 0,
    keys: new Set(),
    sticks: new Map(),
    pi05: null,
    pi05Cameras: [],
    pico: null,
    dataset: null,
    datasetBusy: false,
  };

  function buildPi05Card() {
    window.NeroInferencePanel.build();
    [".sticks", ".intent-readout", ".keyboard-map", ".session-actions", "#pico-connection"].forEach(
      selector => document.querySelector(selector)?.setAttribute("data-web-adapter", ""));
  }

  function buildPicoCard() {
    if ($("pico-panel")) return;
    const panel = document.createElement("section");
    panel.id = "pico-panel"; panel.className = "pico-panel hidden";
    panel.innerHTML = `<div class="pico-head"><span class="pi05-index">P</span><div><strong>PICO 4 Ultra · USB</strong><small>通过 USB/ADB 端口转发连接</small></div><span id="pico-state" class="badge neutral">IDLE</span></div><section class="pico-camera-resource"><strong>公共相机观测</strong><div class="pi05-cameras"><label>外部 RGB<select id="pico-external-index"></select></label><label>腕部 RGB<select id="pico-wrist-index"></select></label></div><div class="pi05-views"><div class="pi05-view"><span>外部视角</span><img id="pico-external-frame"><b>等待画面</b></div><div class="pi05-view"><span>腕部视角</span><img id="pico-wrist-frame"><b>等待画面</b></div></div></section><div class="pico-usb"><div><strong>USB/ADB 接收通道</strong><p id="pico-url">ws://127.0.0.1:8768</p><small>先运行 scripts\\pico_usb_connect.ps1，再让 APK 直接连接此地址。</small><small id="pico-diagnostic">ADB 诊断：等待启动</small></div></div><div class="pico-status"><span>连接 <b id="pico-connected">未连接</b></span><span>追踪 <b id="pico-tracking">--</b></span><span>控制起点 <b id="pico-anchor">--</b></span><span>夹爪 <b id="pico-gripper">--</b></span></div><div class="pico-received-pose"><strong>接收到的 PICO 信号</strong><div class="pico-received-grid"><span>Grip<b id="pico-clutch-signal">--</b></span><span>输入序号<b id="pico-input-sequence">--</b></span><span>Pose 接收<b id="pico-pose-rate">--</b></span><span>位姿年龄<b id="pico-pose-age">--</b></span><span>原始 Trigger<b id="pico-raw-trigger">--</b></span><span>网关覆盖<b id="pico-frame-overwrites">--</b></span></div><code id="pico-pose-position">POS XYZ --</code><code id="pico-pose-rotation-degrees">ROT XYZ --</code><code id="pico-pose-quaternion">Q --</code></div><div class="pico-target-pose"><strong>最后传输到机械臂的目标 TCP</strong><div class="pico-received-grid"><span>发送状态<b id="pico-target-status">--</b></span><span>OSC序号<b id="pico-target-sequence">--</b></span><span>目标年龄<b id="pico-target-age">--</b></span><span>目标来源<b id="pico-target-mode">--</b></span></div><code id="pico-target-position">XYZ --</code><code id="pico-target-quaternion">Q --</code><code id="pico-preview-quaternion">实时预览 Q --</code></div><div class="pico-controls"><strong>怎么控制</strong><p>按住右手 Grip：移动机械臂；右手 Trigger：开合夹爪；左手 Menu：立即停止。松开 Grip、追踪丢失或断开连接时自动 HOLD。</p><div class="pico-sensitivity"><strong>运动增益</strong><label>平移 <output id="pico-translation-gain-value">100%</output><input id="pico-translation-gain" type="range" min="0.25" max="1" step="0.05" value="1"></label><label>旋转 <output id="pico-rotation-gain-value">100%</output><input id="pico-rotation-gain" type="range" min="0.25" max="1" step="0.05" value="1"></label><small id="pico-sensitivity-status">松开 Grip 后可调整；设置将保存为默认值。</small></div><div class="pico-frame-mapping"><strong>空间坐标/旋转校正矩阵</strong><div class="pico-axis-map-grid"><div><strong>位置映射</strong><label>X ← <select id="pico-position-axis-x"></select></label><label>Y ← <select id="pico-position-axis-y"></select></label><label>Z ← <select id="pico-position-axis-z"></select></label></div><div><strong>旋转映射</strong><label>X ← <select id="pico-orientation-axis-x"></select></label><label>Y ← <select id="pico-orientation-axis-y"></select></label><label>Z ← <select id="pico-orientation-axis-z"></select></label></div></div><button id="pico-mapping-default" class="button quiet" type="button">恢复推荐矩阵</button><button id="pico-mapping-apply" class="button" type="button">应用并保存矩阵</button><small id="pico-mapping-status">等待 PICO 状态</small></div><div class="pico-signal-diagnostics"><strong>实时信号链路</strong><div class="pico-received-grid"><span>最后消息<b id="pico-last-message">--</b></span><span>信号年龄<b id="pico-signal-age">--</b></span><span>执行队列<b id="pico-dispatch-queue">--</b></span><span>丢弃位姿<b id="pico-dropped-pose">--</b></span></div><small id="pico-signal-status">等待 PICO 信号</small></div></div><div class="pico-actions"><button id="pico-start" class="button primary" type="button">启动 PICO USB 接收器</button><button id="pico-stop" class="button quiet" type="button">停止 PICO 接收器</button><button id="pico-rebase" class="button quiet" type="button">重置初始位置</button></div><p id="pico-result" class="result">PICO APK 通过 USB/ADB 连接；首条消息直接发送 input_frame。</p>`;
    document.querySelector(".osc-panel")?.append(panel);
    panel.querySelector("#pico-stop")?.insertAdjacentHTML("beforebegin", `<button id="pico-reconnect" class="button" type="button">重新连接 PICO USB</button>`);
    panel.querySelector(".pico-camera-resource .pi05-cameras")?.insertAdjacentHTML("afterend", `<div class="camera-power"><span id="camera-power-pico">相机状态：检查中</span><button id="camera-open-pico" class="button" type="button">打开相机</button><button id="camera-close-pico" class="button quiet" type="button">关闭相机</button></div>`);
    // Keep only the transport state and the unmodified values contained in
    // the most recent input_frame.  Anchor and gripper-feedback state belong
    // to control diagnostics, not to headset input inspection.
    panel.querySelector(".pico-status")?.remove();
    const receivedPose = panel.querySelector(".pico-received-pose");
    if (receivedPose) receivedPose.innerHTML = `<div class="pico-received-grid pico-input-flags"><span>连接状态<b id="pico-link-connection">--</b></span><span>tracking_valid<b id="pico-tracking-valid">--</b></span><span>grip<b id="pico-clutch-signal">--</b></span><span>trigger_value<b id="pico-raw-trigger">--</b></span></div><code id="pico-pose-position">position_m [--]</code><code id="pico-pose-quaternion">orientation_xyzw [--]</code><code id="pico-pose-rotation-degrees">euler_degrees [--]</code>`;
    panel.querySelector(".pico-signal-diagnostics")?.insertAdjacentHTML("afterend", `<details class="pico-advanced-diagnostics"><summary>高级诊断 <small>传输时序、相对位姿映射与校正</small></summary><div class="pico-advanced-grid"><section><strong>传输链路</strong><div class="pico-received-grid"><span>网关序号<b id="pico-gateway-sequence">--</b></span><span>Adapter 序号<b id="pico-adapter-sequence">--</b></span><span>收包间隔<b id="pico-receive-gap">--</b></span><span>ACK 耗时<b id="pico-ack-time">--</b></span><span>执行耗时<b id="pico-dispatch-time">--</b></span><span>序号跳跃<b id="pico-sequence-gaps">--</b></span></div><small id="pico-protocol-note">输入帧合并位姿、Grip 和 Trigger；只保留最新位姿。</small></section><section><strong>相对位姿映射（相对 Grip）</strong><code id="pico-input-translation-delta">PICO 位移 ΔXYZ --</code><code id="pico-mapped-translation-delta">NERO 位移 ΔXYZ --</code><code id="pico-input-rotation-delta">PICO 相对旋转 ΔXYZ --</code><code id="pico-target-rotation-delta">TCP 相对旋转 ΔXYZ --</code><code id="pico-pose-rotation">原始旋转角 XYZ --</code><code id="pico-pose-mapped-rotation">映射后旋转角 XYZ --</code><code id="pico-target-rotation">目标旋转角 XYZ --</code><code id="pico-preview-rotation">预览旋转角 XYZ --</code><code id="pico-orientation-calibration">姿态校正：--</code><code id="pico-orientation-correction">R_mapping --</code><small id="pico-preview-command-state">发送许可：--</small></section></div></details>`);
    // Keep connection health and received controller data together. They are
    // the operator's first stop when checking whether a PICO frame arrived;
    // deep transport timing remains in the collapsed diagnostics section.
    const usb = panel.querySelector(".pico-usb");
    const linkSummary = document.createElement("section"); linkSummary.className = "pico-link-summary";
    linkSummary.innerHTML = "<div class=\"pico-link-summary-head\"><strong>PICO 连接与输入</strong><small>USB 接收的最新原始帧</small></div>";
    [".pico-received-pose"].forEach((selector) => {
      const node = panel.querySelector(selector); if (node) linkSummary.append(node);
    });
    usb?.insertAdjacentElement("afterend", linkSummary);
    const mappingCard = panel.querySelector(".pico-frame-mapping");
    if (mappingCard) mappingCard.innerHTML = `<header class="pico-mapping-header"><strong>坐标映射</strong><b id="pico-active-mapping-state">等待服务状态</b></header><div class="pico-running-mapping"><code id="pico-running-position-map">服务当前 · 位置（追踪空间 → 基座）[--]</code><code id="pico-running-orientation-map">旋转（手柄局部 → TCP 局部）[--]</code></div><div class="pico-map-editor"><section><header><strong>位置</strong><small>PICO 追踪空间 → NERO 基座轴 → TCP 沿基座轴平移</small></header><div class="pico-map-editor-row"><select id="pico-position-axis-x" aria-label="PICO 位置轴映射到基座 X"></select><i>→</i><span>基座 X</span><i>→</i><span>TCP 平移 X</span></div><div class="pico-map-editor-row"><select id="pico-position-axis-y" aria-label="PICO 位置轴映射到基座 Y"></select><i>→</i><span>基座 Y</span><i>→</i><span>TCP 平移 Y</span></div><div class="pico-map-editor-row"><select id="pico-position-axis-z" aria-label="PICO 位置轴映射到基座 Z"></select><i>→</i><span>基座 Z</span><i>→</i><span>TCP 平移 Z</span></div></section><section><header><strong>旋转</strong><small>PICO 手柄局部轴 → TCP 局部轴 → TCP 绕自身轴旋转</small></header><div class="pico-map-editor-row"><select id="pico-orientation-axis-x" aria-label="PICO 局部旋转轴映射到 TCP 局部 X"></select><i>→</i><span>TCP 局部 X</span><i>→</i><span>绕自身 X</span></div><div class="pico-map-editor-row"><select id="pico-orientation-axis-y" aria-label="PICO 局部旋转轴映射到 TCP 局部 Y"></select><i>→</i><span>TCP 局部 Y</span><i>→</i><span>绕自身 Y</span></div><div class="pico-map-editor-row"><select id="pico-orientation-axis-z" aria-label="PICO 局部旋转轴映射到 TCP 局部 Z"></select><i>→</i><span>TCP 局部 Z</span><i>→</i><span>绕自身 Z</span></div></section></div><div class="pico-mapping-actions"><button id="pico-mapping-default" class="button quiet" type="button">恢复推荐</button><button id="pico-mapping-apply" class="button" type="button">保存</button></div><small id="pico-mapping-status" class="pico-mapping-status"></small>`;
    const fold = (selector, title, hint) => {
      const section = panel.querySelector(selector); if (!section) return;
      const details = document.createElement("details"); details.className = "pico-settings";
      const summary = document.createElement("summary"); summary.innerHTML = `<span>${title}</span><small>${hint}</small>`;
      const body = document.createElement("div"); body.className = section.className;
      section.querySelector("strong")?.remove();
      while (section.firstChild) body.append(section.firstChild);
      details.append(summary, body); section.replaceWith(details);
    };
    fold(".pico-sensitivity", "运动增益", "平移 / 旋转 · 25%–100%");
    // Grip 按下时会自动以最新机械臂反馈建立锚点，故不再暴露一个
    // 容易误解为机械臂运动命令的手动重置按钮。
    panel.querySelector("#pico-rebase")?.remove();
    [".session-bar .range-field", ".sticks", ".intent-readout", ".keyboard-map", ".session-actions", "#pico-connection"].forEach((selector) => document.querySelector(selector)?.setAttribute("data-web-adapter", ""));
  }

  function buildDatasetCard() {
    if ($("dataset-panel")) return;
    const panel = document.createElement("section");
    panel.id = "dataset-panel"; panel.className = "panel dataset-panel";
    panel.innerHTML = `
      <div class="dataset-head"><div><p class="section-label">DATA COLLECTION</p><h2>数据采集</h2></div><span id="dataset-state" class="badge neutral">未采集</span></div>
      <div class="dataset-fields"><label>任务名称<input id="dataset-task" value="red_cube_to_tray" maxlength="120"></label><label>自然语言指令<input id="dataset-description" value="pick up the red cube and place it in the tray" maxlength="500"></label></div>
      <div class="dataset-summaries">
        <section class="dataset-source"><strong>当前采集来源</strong><div id="dataset-source-summary">正在读取当前控制源和相机状态…</div></section>
        <section class="dataset-content"><strong>采集内容 · 原始数据</strong><div id="dataset-content-summary">自然语言目标、双 RGB、关节/夹爪反馈、TCP 与控制目标。</div></section>
      </div>
      <div class="dataset-actions"><button id="dataset-start" class="button primary" type="button">开始采集</button><button id="dataset-stop" class="button quiet" type="button">结束并保存</button><button id="dataset-failed" class="button quiet" type="button">失败并归档</button></div>
      <div class="dataset-readout"><span>运行时间<b id="dataset-duration">0.0 s</b></span><span>相机实际 / 目标频率<b id="dataset-frames">各目标 20 Hz</b></span><span>状态实际 / 目标频率<b id="dataset-robot-rate">目标 50 Hz</b></span><span>OSC接口输入<b id="dataset-inputs">0 条</b></span><span>丢帧 / 输入缺口<b id="dataset-drops">0</b></span><span>数据门禁<b id="dataset-quality">未评估</b></span><span>采样拒绝<b id="dataset-rejected">0</b></span><span>写盘背压<b id="dataset-backpressure">0</b></span><span>已写入<b id="dataset-bytes">0 B</b></span><span>保存位置<b id="dataset-path">--</b></span></div>
      <p id="dataset-result" class="result">只读采集，不获得额外 CAN 写权限。</p>`;
    document.querySelector(".osc-card")?.insertAdjacentElement("afterend", panel);
  }

  const canvas = $("workspace");
  const ctx = canvas?.getContext("2d");
  const finite = (value, fallback = 0) => Number.isFinite(Number(value)) ? Number(value) : fallback;
  const fixed = (value, digits = 2) => Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : "--";
  const controllerModeLabel = (value) => {
    const code = Number(value);
    const labels = {
      0: "待机",
      1: "CAN 指令控制",
      2: "示教模式",
      3: "以太网控制",
      4: "Wi-Fi 控制",
      5: "远程控制",
      6: "联动示教输入",
      7: "离线轨迹",
      8: "TCP 控制",
    };
    return Number.isInteger(code) ? `${labels[code] || "未知控制模式"}（${code}）` : "--";
  };

  async function api(path, method = "GET", body, timeout = method === "GET" ? 900 : 7000) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeout);
    try {
      const response = await fetch(path, {
        method,
        headers: { "Content-Type": "application/json" },
        body: body === undefined ? undefined : JSON.stringify(body),
        cache: "no-store",
        signal: controller.signal,
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok || !payload.ok) throw new Error(payload.error || `HTTP ${response.status}`);
      return payload.data;
    } finally {
      clearTimeout(timer);
    }
  }

  const delay = (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds));

  async function reloadWhenControlServiceReturns() {
    // Give the old process time to exit first. Polling too early could reload
    // the page from the instance that is about to be terminated.
    await delay(1200);
    while (Date.now() < state.resetPendingUntil) {
      try {
        await api("/api/health", "GET", undefined, 3000);
        window.location.reload();
        return;
      } catch (_) {
        await delay(400);
      }
    }
    state.resetPendingUntil = 0;
    $("maintenance-result").textContent = "\u5df2\u63d0\u4ea4\u91cd\u7f6e\uff0c\u8bf7\u5237\u65b0\u9875\u9762\u3002";
    phase("\u63a7\u5236\u670d\u52a1\u6062\u590d\u8d85\u65f6", true);
  }

  function phase(text, error = false) {
    for (const id of ["phase-result", "operator-phase-label"]) {
      const element = $(id);
      if (element) {
        element.textContent = text;
        element.style.color = error ? "var(--red)" : "var(--amber)";
      }
    }
  }

  function badge(id, text, tone = "neutral") {
    const element = $(id);
    if (element) {
      element.textContent = text;
      element.className = `badge ${tone}`;
    }
  }

  function session() {
    return state.osc?.session || { state: "IDLE", id: null, client_id: null, mode: null, execution_mode: null, input_source: null };
  }

  let cpvBusy = false;
  const cpvFields = [
    { key: "cv_rad_s", id: "speed", min: 0.001, fallback: [3.141, 3.926] },
    { key: "acc_dcc_rad_s2", id: "acceleration", min: 0.01, fallback: [10, 10] },
  ];
  const cpvGroups = [
    { label: "J1–J3", suffix: "", start: 0, end: 3 },
    { label: "J4–J7", suffix: "-group2", start: 3, end: 7 },
  ];
  const groupValue = (value, index) => Array.isArray(value) ? value[index] : value;

  function renderCpvProfile() {
    const transport = state.osc?.transport || {};
    const values = transport.cpv_parameters?.status === "available" ? transport.cpv_parameters.values || {} : {};
    const defaults = transport.cpv_profile_defaults || {};
    const display = value => Number.isFinite(value) ? value.toFixed(3) : "--";
    const summarize = row => {
      if (!row?.length || !row.every(Number.isFinite)) return "--";
      const lo = Math.min(...row), hi = Math.max(...row);
      return lo === hi ? display(lo) : `${display(lo)}–${display(hi)}`;
    };
    cpvGroups.forEach(({ suffix, start, end }, index) => {
      const cv = values.cv?.slice(start, end);
      const acc = values.acc?.slice(start, end);
      const dcc = values.dcc?.slice(start, end);
      $("cpv-running-speed" + suffix).textContent = summarize(cv);
      $("cpv-running-acceleration" + suffix).textContent = `ACC ${summarize(acc)} / DCC ${summarize(dcc)}`;
      $("cpv-startup-speed" + suffix).textContent = display(groupValue(defaults.cv_rad_s, index));
      $("cpv-startup-acceleration" + suffix).textContent =
        `ACC ${display(groupValue(defaults.acc_rad_s2, index))} / DCC ${display(groupValue(defaults.dcc_rad_s2, index))}`;
      cpvFields.forEach(({ key, id, min, fallback }) => {
        const input = $(`cpv-${id}-input${suffix}`);
        const upper = groupValue(transport.cpv_maintenance_limits?.[key], index) ?? fallback[index];
        const running = id === "speed" ? cv : [...(acc || []), ...(dcc || [])];
        const saved = groupValue(id === "speed" ? defaults.cv_rad_s : defaults.acc_rad_s2, index);
        const initial = running?.length && running.every(v => v === running[0]) ? running[0] : saved;
        input.max = upper;
        $(`cpv-${id}-range${suffix}`).textContent = `${min}–${upper}`;
        if (!input.value && Number.isFinite(initial) && initial >= min && initial <= upper) input.value = initial;
      });
    });
  }

  async function applyCpvProfile(readOnly = false) {
    if (cpvBusy) return;
    cpvBusy = true;
    const output = $("cpv-maintenance-result");
    $("apply-cpv-profile").disabled = $("read-cpv-profile").disabled = true;
    try {
      let result;
      if (readOnly) {
        output.textContent = "正在读取硬件 CPV 参数…";
        result = await api("/api/osc/cpv-parameters/read-only", "GET", null, 45000);
      } else {
        const values = {};
        for (const { key, id, min, fallback } of cpvFields) {
          values[key] = cpvGroups.map(({ label, suffix }, index) => {
            const raw = $(`cpv-${id}-input${suffix}`).value;
            const value = Number(raw);
            const upper = groupValue(state.osc?.transport?.cpv_maintenance_limits?.[key], index) ?? fallback[index];
            if (!raw.trim() || !Number.isFinite(value) || value < min || value > upper) {
              throw new Error(`${label} ${id === "speed" ? "CV" : "ACC/DCC"} 必须在 ${min}–${upper} 内`);
            }
            return value;
          });
        }
        output.textContent = "正在设置整组硬件参数并核验七关节读回…";
        result = await api("/api/osc/cpv-parameters", "POST", { values, save_startup: Boolean($("cpv-save-startup").checked) }, 75000);
      }
      state.osc.transport ||= {};
      state.osc.transport.cpv_parameters = readOnly ? result.cpv_parameters : result.readback;
      if (result.cpv_profile_defaults) state.osc.transport.cpv_profile_defaults = result.cpv_profile_defaults;
      renderCpvProfile();
      output.textContent = readOnly ? "硬件读回值已刷新" : result.saved_startup
        ? "整组硬件参数已应用并核验，已保存为启动配置"
        : "整组硬件参数已应用并核验；服务启动配置未改变";
    } catch (error) {
      output.textContent = `${readOnly ? "读取" : "设置"}失败：${error.message}${readOnly ? "" : "。硬件顺序写入不支持原子回滚，请刷新读回确认实际值"}`;
    } finally {
      cpvBusy = false;
      $("apply-cpv-profile").disabled = $("read-cpv-profile").disabled = false;
    }
  }

  let tuningEditRevision = null;
  let tuningBusy = false;
  function renderOscTuning(resetDraft = false) {
    const tuning = state.osc?.transport?.osc_tuning;
    const container = $("osc-tuning-fields");
    if (!container || !tuning?.fields) return;
    const display = (value, scale) => Number((Number(value) * scale).toPrecision(8));
    if (tuningEditRevision === null || resetDraft) {
      container.innerHTML = Object.entries(tuning.fields).map(([key, spec]) => {
        const min = display(spec.min, spec.scale), max = display(spec.max, spec.scale);
        return `<tr><td>${escapeHtml(spec.label)}<small>${escapeHtml(key)}</small></td>` +
          `<td id="tuning-running-${key}"></td><td><input id="tuning-edit-${key}" type="number" step="any" min="${min}" max="${max}" value="${display(tuning.running[key], spec.scale)}" aria-label="${escapeHtml(spec.label)}编辑值"></td>` +
          `<td>${min}–${max} ${escapeHtml(spec.unit)}</td><td id="tuning-startup-${key}"></td></tr>`;
      }).join("");
      tuningEditRevision = tuning.revision;
    }
    for (const [key, spec] of Object.entries(tuning.fields)) {
      const running = $("tuning-running-" + key), startup = $("tuning-startup-" + key);
      if (running) running.textContent = `${display(tuning.running[key], spec.scale)} ${spec.unit}`;
      if (startup) startup.textContent = `${display(tuning.startup[key], spec.scale)} ${spec.unit}`;
    }
  }

  async function applyOscTuning() {
    if (tuningBusy) return;
    const tuning = state.osc?.transport?.osc_tuning;
    const output = $("osc-tuning-result");
    if (!tuning) { output.textContent = "设置失败：等待控制服务加载 OSC 参数"; return; }
    tuningBusy = true;
    $("apply-osc-tuning").disabled = true;
    try {
      const values = {};
      for (const [key, spec] of Object.entries(tuning.fields)) {
        const raw = $("tuning-edit-" + key).value;
        const value = Number(raw) / spec.scale;
        if (!raw.trim() || !Number.isFinite(value) || value < spec.min - 1e-12 || value > spec.max + 1e-12) {
          throw new Error(`${spec.label}超出建议范围`);
        }
        values[key] = Math.min(spec.max, Math.max(spec.min, value));
      }
      output.textContent = "正在应用整组参数…";
      const save = Boolean($("osc-tuning-save").checked);
      const result = await api("/api/osc/tuning", "POST", {
        values, save_startup: save, expected_revision: tuningEditRevision,
      });
      state.osc.transport.osc_tuning = result.tuning;
      renderOscTuning(true);
      output.textContent = save ? "整组参数已应用到当前运行，并保存为启动配置" : "整组参数已应用到当前运行；启动配置未改变";
    } catch (error) {
      output.textContent = `设置失败：${error.message}`;
    } finally {
      tuningBusy = false;
      $("apply-osc-tuning").disabled = false;
    }
  }

  const isShadowSession = (current) => (current.execution_mode || current.mode) === "shadow";

  function canSendNonzero(allowHoldReadyResume = false) {
    const current = session();
    const diagnostic = state.osc?.diagnostics || {};
    const shadow = isShadowSession(current);
    if (allowHoldReadyResume && diagnostic.trajectory_state === "HOLD_READY" &&
        current.state === "ACTIVE" && current.client_id === clientId) {
      // Let the backend resynchronise the servo command state and restore TRACKING from the
      // current client's fresh deadman packet.
      return true;
    }
    const common = current.state === "ACTIVE" &&
      current.client_id === clientId &&
      state.osc?.execution?.accepting_targets === true;
    if (!common) {
      return false;
    }
    return (shadow || state.osc?.authority?.servo_mode === "TRACKING") &&
      diagnostic.trajectory_state === "RUNNING";
  }

  function permissionReason() {
    const current = session();
    if (current.state !== "ACTIVE") return "会话未处于 ACTIVE";
    if (current.client_id !== clientId) return "会话属于其他客户端";
    if (state.osc?.diagnostics?.trajectory_state === "FAULT") return `FAULT · ${state.osc.diagnostics.trajectory_brake_reason || "轨迹故障"}`;
    if (state.osc?.execution?.accepting_targets !== true) return "等待 OSC 输入权限";
    if (!isShadowSession(current) && state.osc?.authority?.servo_mode !== "TRACKING") return "等待进入 TRACKING";
    if (state.osc?.diagnostics?.trajectory_state !== "RUNNING") return "等待遥操轨迹运行";
    return "";
  }

  function resetWebAdapter() {
    state.requestGeneration += 1;
    state.webAdapterActive = false;
    state.webAdapterSessionId = null;
    state.webBinding = null;
    state.webAdapterEpoch = null;
    state.intentMoving = false;
    state.intentGesture = 0;
    state.intentBusy = false;
    resetInput();
  }

  function updateOscState(osc, authoritative = false) {
    if (!osc) return false;
    const sequence = Number(osc.state_sequence || osc.session?.sequence || 0);
    if (!authoritative && sequence < state.latestSequence) return false;
    state.latestSequence = sequence;
    state.osc = osc;
    state.oscSequence = Math.max(state.oscSequence, Number(osc.command?.sequence || osc.session?.sequence || 0));
    return true;
  }

  async function selectOutputMode(mode) {
    if (state.outputModeBusy || !state.osc?.output_switch?.allowed) return;
    if (mode === state.osc.output_mode && !state.osc.output_switch.selection_error) return;
    const generation = ++state.requestGeneration;
    state.outputModeBusy = true;
    render();
    try {
      const result = await api("/api/osc/output-mode", "POST", { mode, client_id: clientId }, 10000);
      if (generation !== state.requestGeneration) return;
      updateOscState(result.state);
      render();
      phase("输出模式已选择。请重新连接输入适配器；不会自动恢复运动。");
    } catch (error) {
      if (generation !== state.requestGeneration) return;
      phase(`输出模式切换失败：${error.message}`, true);
      const osc = await api("/api/osc/state", "GET").catch(() => null);
      if (generation === state.requestGeneration) updateOscState(osc);
    } finally {
      state.outputModeBusy = false;
      render();
    }
  }

  const selectedAdapter = () => $("input-adapter")?.value || "web";
  function applyAdapterSelection() {
    const pi = selectedAdapter() === "pi05";
    const pico = selectedAdapter() === "pico";
    document.querySelectorAll("[data-web-adapter]").forEach((element) => element.classList.toggle("hidden", pi || pico));
    $("pi05-panel")?.classList.toggle("hidden", !pi);
    $("pico-panel")?.classList.toggle("hidden", !pico);
    const note = document.querySelector(".osc-panel .section-note");
    if (note) note.textContent = pi ? "模型推理会查看两路相机画面，按起点相对 Nero Chunk 自动生成并执行下一步机械臂动作。" : pico ? "用 PICO 手柄遥控机械臂：按住右手 Grip 才会移动，松开即停止。" : "用网页摇杆控制机械臂；系统会自动把摇杆动作变成机械臂末端的目标位置。";
    if (pi || pico) {
      const adapter = selectedAdapter();
      // Populate both selectors before opening: an empty select coerces to
      // index 0 and can accidentally open the external camera twice.
      void (async () => {
        await loadSharedCameras();
        if (selectedAdapter() === adapter && !state.cameras?.ready) await activateSharedCameras();
      })();
    }
    render();
  }

  function renderPico() {
    const pico = state.pico || {}; const gateway = pico.gateway || {};
    const gatewayReady = gateway.ready === true;
    const gatewayConnected = gateway.connection_active === true;
    const gatewayError = gateway.error || (gateway.enabled === false ? "PICO USB 接收器已禁用" : "8768 端口尚未监听");
    $("pico-state").textContent = pico.state || "IDLE";
    picoText("pico-link-connection", pico.connected && gatewayConnected ? "已连接" : "未连接");
    picoText("pico-tracking-valid", gateway.input_frame_tracking_valid === true ? "true" : gateway.input_frame_tracking_valid === false ? "false" : "--");
    $("pico-url").textContent = gatewayReady && gateway.ws_url ? `APK USB/ADB 连接 ${gateway.ws_url}` : `WebSocket 未监听：${gatewayError}`;
    $("pico-result").textContent = !gatewayReady
      ? `PICO 接收器未就绪：${gatewayError}。请检查控制台进程和端口 8768。`
      : pico.last_error || gateway.error || (gateway.connection_active ? "PICO USB 已连接；按住右手 Grip 开始定义 Anchor。" : "运行 pico_usb_connect.ps1 后，让 APK 连接 127.0.0.1:8768。 ");
    const reconnectState = gateway.last_usb_reconnect_error ? `ADB恢复失败：${gateway.last_usb_reconnect_error}` : gateway.last_usb_reconnect_at ? `ADB转发已恢复（${gateway.last_usb_reconnect_source || "自动"}）` : "等待 ADB 转发";
    const diagnostic = gatewayReady
      ? `连接尝试 ${gateway.connection_attempts || 0} 次 · ${gateway.connection_stage || "idle"}${gateway.last_client && gateway.last_client !== "unknown" ? ` · ${gateway.last_client}` : ""}${gateway.last_connection_error ? ` · ${gateway.last_connection_error}` : ""} · ${reconnectState}`
      : `USB 诊断：${gatewayError}`;
    const diagnosticNode = $("pico-result");
    if (diagnosticNode && gatewayReady) diagnosticNode.title = diagnostic;
    const diagnosticText = $("pico-diagnostic");
    if (diagnosticText) diagnosticText.textContent = diagnostic;
    renderPicoDetails(pico, gateway);
    $("pico-start").disabled = Boolean(gateway.session_id) || session().state === "ACTIVE" && selectedAdapter() !== "pico";
    $("pico-stop").disabled = !gateway.session_id && pico.state === "IDLE";
    if ($("pico-reconnect")) $("pico-reconnect").disabled = !gateway.session_id || gatewayConnected;
    $("pico-start").textContent = "启动 PICO 接收器";
    $("pico-stop").textContent = "停止 PICO 接收器";
    if (!gatewayReady && !gateway.error && gateway.enabled !== false) $("pico-result").textContent = "PICO 接收器正在启动，等待 8768 端口监听。";
    if (gatewayReady && !pico.last_error && !gateway.error) $("pico-result").textContent = gateway.connection_active ? "APK 已通过 USB 连接。按住右手 Grip 后再移动手柄，即可控制机械臂。" : gateway.last_usb_reconnect_error ? `USB 热插拔恢复失败：${gateway.last_usb_reconnect_error}` : "等待 PICO USB 连接；服务会自动恢复 ADB 转发，也可点击“重新连接 PICO USB”。";
  }

  const PICO_AXIS_OPTIONS = ["x", "-x", "y", "-y", "z", "-z"];
  function picoText(id, value) { const node = $(id); if (node) node.textContent = value; }
  function axisChoice(row) { const i = row.findIndex((value) => Number(value) !== 0); return i < 0 ? "x" : `${Number(row[i]) < 0 ? "-" : ""}${["x", "y", "z"][i]}`; }
  function choiceRow(choice) { const sign = choice.startsWith("-") ? -1 : 1; const axis = choice.replace("-", ""); return ["x", "y", "z"].map((value) => value === axis ? sign : 0); }
  function mappingDeterminant(matrix) { return matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1]) - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0]) + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0]); }
  function rotationAxisMap(matrix) {
    const sign = Math.sign(mappingDeterminant(matrix)) || 1;
    return matrix.map((row) => row.map((value) => sign * value));
  }
  function mappingChoices(kind) { return ["x", "y", "z"].map((axis) => $("pico-" + kind + "-axis-" + axis)?.value || ""); }
  function validMappingChoices(choices) { return choices.every((choice) => PICO_AXIS_OPTIONS.includes(choice)) && new Set(choices.map((choice) => choice.replace("-", ""))).size === 3; }
  function mappingFromChoices(kind, orientationFrameMap) {
    const choices = mappingChoices(kind);
    if (!validMappingChoices(choices)) throw new Error(`${kind === "position" ? "位置" : "旋转"}映射必须各使用一次 X、Y、Z 轴`);
    const matrix = choices.map(choiceRow);
    if (kind !== "orientation") return matrix;
    if (mappingDeterminant(matrix) < 0) throw new Error("旋转轴必须构成右手坐标系");
    // The UI edits the physical axial-vector effect A = det(C)C. Preserve
    // the server frame map's chirality when converting A back to C so an
    // unchanged save remains byte-for-byte equivalent to the active map.
    const chirality = Array.isArray(orientationFrameMap) ? (Math.sign(mappingDeterminant(orientationFrameMap)) || 1) : 1;
    return matrix.map((row) => row.map((value) => chirality * value));
  }
  function renderPicoDetails(pico, gateway) {
    const mapping = pico.mapping || {}; const fmt = (values, n = 3) => Array.isArray(values) ? values.map((v) => fixed(v, n)).join(", ") : "--";
    const rawPosition = gateway.input_frame_position_m || pico.input_position_m;
    const rawOrientation = gateway.input_frame_orientation_xyzw || pico.input_orientation_xyzw;
    const rawGrip = gateway.input_frame_grip ?? pico.input_grip;
    picoText("pico-clutch-signal", rawGrip === true ? "true" : rawGrip === false ? "false" : "--");
    picoText("pico-raw-trigger", Number.isFinite(Number(gateway.input_frame_trigger_value)) ? Number(gateway.input_frame_trigger_value).toFixed(3) : "--");
    const unityEuler = gateway.input_frame_unity_euler_from_quaternion_degrees;
    const hasUnityEuler = Array.isArray(unityEuler) && unityEuler.length === 3 && unityEuler.every((value) => Number.isFinite(Number(value)));
    picoText("pico-pose-position", `position_m [${fmt(rawPosition)}]`);
    picoText("pico-pose-quaternion", `orientation_xyzw [${fmt(rawOrientation)}]`);
    picoText("pico-pose-rotation-degrees", hasUnityEuler ? `euler_degrees [${fmt(unityEuler, 1)}]° · Unity Z→X→Y` : "euler_degrees [--] · 等待有效四元数");
    picoText("pico-gateway-sequence", gateway.last_message_sequence ?? "--"); picoText("pico-adapter-sequence", pico.input_sequence ?? "--"); picoText("pico-receive-gap", Number.isFinite(Number(gateway.last_receive_gap_ms)) ? `${Number(gateway.last_receive_gap_ms).toFixed(1)} ms` : "--"); picoText("pico-ack-time", Number.isFinite(Number(gateway.last_ack_processing_ms)) ? `${Number(gateway.last_ack_processing_ms).toFixed(1)} ms` : "--"); picoText("pico-dispatch-time", Number.isFinite(Number(gateway.last_dispatch_duration_ms)) ? `${Number(gateway.last_dispatch_duration_ms).toFixed(1)} ms` : "--"); picoText("pico-sequence-gaps", gateway.sequence_gap_count ?? 0);
    picoText("pico-pose-rotation", `原始旋转角 XYZ ${fmt(pico.input_rotation_degrees, 1)}°`); picoText("pico-pose-mapped-rotation", `映射后旋转角 XYZ ${fmt(pico.mapped_input_rotation_degrees, 1)}°`);
    picoText("pico-input-translation-delta", `PICO 位移 ΔXYZ ${fmt(pico.input_translation_from_anchor_m)} m`); picoText("pico-mapped-translation-delta", `NERO 位移 ΔXYZ ${fmt(pico.mapped_translation_from_anchor_m)} m`); picoText("pico-input-rotation-delta", `PICO 相对旋转 ΔXYZ ${fmt(pico.input_rotation_from_anchor_degrees, 1)}°`); picoText("pico-target-rotation-delta", `TCP 相对旋转 ΔXYZ ${fmt(pico.target_rotation_from_anchor_degrees, 1)}°`);
    const target = pico.last_target_pose || {};
    picoText("pico-target-status", pico.last_target_status || "NONE"); picoText("pico-target-sequence", pico.last_target_osc_sequence ?? "--"); picoText("pico-target-age", Number.isFinite(Number(pico.last_target_age_ms)) ? `${Number(pico.last_target_age_ms).toFixed(0)} ms` : "--"); picoText("pico-target-mode", pico.target_pose_mode || "--");
    picoText("pico-target-position", `XYZ ${fmt(target.position_m)} m`); picoText("pico-target-quaternion", `Q ${fmt(target.orientation_xyzw)}`); picoText("pico-preview-quaternion", `实时预览 Q ${fmt(pico.absolute_orientation_preview_xyzw)}`);
    picoText("pico-target-rotation", `目标旋转角 XYZ ${fmt(pico.target_rotation_degrees, 1)}°`); picoText("pico-preview-rotation", `预览旋转角 XYZ ${fmt(pico.absolute_orientation_preview_degrees, 1)}°`); picoText("pico-orientation-calibration", `姿态校正：${pico.orientation_calibration_status || "--"}`); picoText("pico-orientation-correction", Array.isArray(pico.orientation_correction_matrix) ? `R_mapping = ${pico.orientation_correction_matrix.map((row) => `[${fmt(row, 2)}]`).join(" ")}` : "R_mapping --"); picoText("pico-preview-command-state", `发送许可：${pico.orientation_command_enabled ? "Grip 已按下 · 已发送" : "Grip 已释放 · 仅预览"}`);
    renderPicoSensitivity(pico);
    const recommendedMaps = { position: mapping.recommended_position_axis_map, orientation: mapping.recommended_orientation_axis_map };
    const serverMaps = {
      position: mapping.position_axis_map || recommendedMaps.position,
      orientation: mapping.orientation_axis_map || recommendedMaps.orientation,
    };
    if (!Array.isArray(serverMaps.position) || !Array.isArray(serverMaps.orientation)) return;
    const mapValues = (matrix) => matrix.map(axisChoice).map((choice) => choice.toUpperCase());
    // A rotation axis is an axial vector. For a handedness-changing frame
    // matrix C, its visible axis map is det(C) * C, while quaternion mapping
    // itself remains C R C^T in the adapter.
    const orientationAxisMap = rotationAxisMap(serverMaps.orientation);
    const override = state.picoMappingOverride;
    if (override && JSON.stringify(override) === JSON.stringify(serverMaps)) state.picoMappingOverride = null;
    const draft = state.picoMappingDraft;
    const serverPositionChoices = serverMaps.position.map(axisChoice);
    const serverOrientationChoices = orientationAxisMap.map(axisChoice);
    const hasUnsavedMapping = Boolean(draft && (JSON.stringify(draft.positionChoices) !== JSON.stringify(serverPositionChoices) || JSON.stringify(draft.orientationChoices) !== JSON.stringify(serverOrientationChoices)));
    picoText("pico-running-position-map", `服务当前 · 位置（追踪空间 → 基座）[${serverPositionChoices.map((choice) => choice.toUpperCase()).join(", ")}]`);
    picoText("pico-running-orientation-map", `旋转（手柄局部 → TCP 局部）[${mapValues(orientationAxisMap).join(", ")}]`);
    picoText("pico-active-mapping-state", hasUnsavedMapping ? "待保存" : (mapping.persisted ? (mapping.verified ? "推荐" : "自定义") : "临时"));
    const displayedMaps = state.picoMappingOverride || serverMaps;
    const displayedChoices = {
      position: draft?.positionChoices || displayedMaps.position.map(axisChoice),
      orientation: draft?.orientationChoices || rotationAxisMap(displayedMaps.orientation).map(axisChoice),
    };
    [["position", displayedChoices.position], ["orientation", displayedChoices.orientation]].forEach(([kind, choices]) => ["x", "y", "z"].forEach((axis, index) => {
      const select = $(`pico-${kind}-axis-${axis}`); if (!select) return;
      if (!select.options.length) select.innerHTML = PICO_AXIS_OPTIONS.map((value) => `<option value="${value}">PICO ${value.toUpperCase()}</option>`).join("");
      if (document.activeElement !== select) select.value = choices[index];
      select.disabled = state.picoMappingBusy;
    }));
    picoText("pico-mapping-status", state.picoMappingStatus || "");
    if ($("pico-mapping-default")) $("pico-mapping-default").disabled = !Array.isArray(recommendedMaps.position) || !Array.isArray(recommendedMaps.orientation);
    if ($("pico-mapping-apply")) $("pico-mapping-apply").disabled = state.picoMappingBusy || state.picoMappingInvalid;
    const dispatcher = gateway.dispatcher || {};
    picoText("pico-last-message", gateway.last_message_type || "--"); picoText("pico-signal-age", Number.isFinite(Number(gateway.last_signal_age_ms)) ? `${Number(gateway.last_signal_age_ms).toFixed(0)} ms` : "--"); picoText("pico-dispatch-queue", `${dispatcher.queue_depth ?? 0} / ${dispatcher.max_queue_depth ?? 0}`); picoText("pico-dropped-pose", dispatcher.overwritten_input_frames ?? gateway.input_frame_overwrites ?? 0);
      picoText("pico-signal-status", gateway.last_dispatch_error ? `OSC执行异常：${gateway.last_dispatch_error}` : gateway.connection_state === "CONNECTED" ? "USB 收包与 OSC 执行已解耦；只保留最新位姿。" : (gateway.connection_state || "等待 PICO USB 信号"));
  }

  function renderPicoSensitivity(pico) {
    const mapping = pico.mapping || {};
    const adjustable = mapping.adjustable !== false;
    [["translation", Number(mapping.translation_gain ?? 1)], ["rotation", Number(mapping.rotation_gain ?? 1)]].forEach(([kind, gain]) => {
      const input = $(`pico-${kind}-gain`);
      if (input && document.activeElement !== input) input.value = String(gain);
      picoText(`pico-${kind}-gain-value`, `${Math.round(Number(input?.value ?? gain) * 100)}%`);
      if (input) input.disabled = !adjustable;
    });
    picoText("pico-sensitivity-status", adjustable ? "25%–100%；设置将保存为默认值。" : "请先松开 Grip 再调整；当前目标保持不变。");
  }

  async function submitPicoSensitivity() {
    const translation = Number($("pico-translation-gain")?.value);
    const rotation = Number($("pico-rotation-gain")?.value);
    try {
      const result = await api("/api/adapters/pico/sensitivity", "POST", {
        session_id: session().id, client_id: clientId, translation_gain: translation, rotation_gain: rotation,
      });
      if (!result.accepted) throw new Error(result.message || result.reason || "增益未接受");
      state.pico = { ...(state.pico || {}), mapping: { ...((state.pico || {}).mapping || {}),
        translation_gain: result.translation_gain, rotation_gain: result.rotation_gain, adjustable: result.adjustable } };
      picoText("pico-sensitivity-status", "运动增益已应用并保存到 runtime.json。");
      render();
    } catch (error) { picoText("pico-sensitivity-status", `设置失败：${error.message}`); }
  }

  async function submitPicoMapping() {
    let position; let orientation;
    const activeOrientationMap = (state.pico?.mapping || {}).orientation_axis_map;
    try {
      position = mappingFromChoices("position");
      orientation = mappingFromChoices("orientation", activeOrientationMap);
      state.picoMappingInvalid = false;
    } catch (error) {
      state.picoMappingInvalid = true; state.picoMappingStatus = error.message; render(); return;
    }
    state.picoMappingDraft = { positionChoices: mappingChoices("position"), orientationChoices: mappingChoices("orientation") };
    state.picoMappingBusy = true; state.picoMappingStatus = "正在应用并保存矩阵…"; render();
    try {
      const result = await api("/api/adapters/pico/mapping", "POST", { session_id: session().id, client_id: clientId, position_axis_map: position, orientation_axis_map: orientation });
      if (!result.accepted) throw new Error(result.message || result.reason || "矩阵未接受");
      const maps = { position: result.position_axis_map, orientation: result.orientation_axis_map };
      state.picoMappingOverride = maps;
      state.pico = { ...(state.pico || {}), mapping: { ...((state.pico || {}).mapping || {}), verified: result.mapping_verified, position_axis_map: maps.position, orientation_axis_map: maps.orientation } };
      state.picoMappingDraft = null;
      state.picoMappingInvalid = false;
      state.picoMappingStatus = result.persisted ? "已保存" : "已应用，未持久化";
    } catch (error) { state.picoMappingStatus = `保存失败：${error.message}`; }
    finally { state.picoMappingBusy = false; render(); }
  }
  async function resetPicoAnchor() { try { state.pico = await api("/api/adapters/pico/rebase", "POST", { session_id: session().id, client_id: clientId }); render(); } catch (error) { phase(`PICO 重置失败：${error.message}`, true); } }
  const datasetSourceLabel = (source) => ({ web: "网页摇杆", pi05: "模型推理", pico: "PICO 4 Ultra", external: "外部 OSC 客户端" }[source] || source || "未连接");
  const escapeHtml = value => String(value).replace(/[&<>"']/g, char => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[char]));
  const datasetBytes = (value) => {
    const bytes = Math.max(0, Number(value) || 0); const units = ["B", "KB", "MB", "GB"]; let index = 0; let size = bytes;
    while (size >= 1024 && index < units.length - 1) { size /= 1024; index += 1; }
    return `${size.toFixed(index ? 1 : 0)} ${units[index]}`;
  };
  function datasetDetails(data) { return data.recording ? data : (data.last_episode || data); }
  function datasetPreview() {
    const input_context = state.dataset?.input_context || {};
    const control_source = input_context.control_source; const config = state.cameras?.config || {}; const sources = state.cameras?.sources || {};
    const camera_sources = Object.fromEntries(["external", "wrist"].map((source) => {
      const status = state.dataset?.camera_sources?.[source] || sources[source] || {}; const item = config[source] || status;
      return [source, { source, label: source === "external" ? "外部 RGB" : "腕部 RGB", folder: source === "external" ? "front" : "wrist",
        index: item.index, width: item.width, height: item.height, saved_width: status.dataset_size?.[0] || item.width, saved_height: status.dataset_size?.[1] || item.height, preview_width: status.preview_size?.[0], preview_height: status.preview_size?.[1], available: status.available === true,
        frame_available: status.frame_available === true, captured_frames: 0, dropped_frames: 0 }];
    }));
    return { control_source, input_context, camera_sources };
  }
  function renderDatasetSources(data) {
    const source = data.control_source; const cameras = data.camera_sources || {};
    const rows = Object.values(cameras).map((camera) => {
      const width = camera.saved_width || camera.dataset_size?.[0] || camera.width;
      const height = camera.saved_height || camera.dataset_size?.[1] || camera.height;
      const resolution = width && height ? `保存 ${width} × ${height}` : "保存规格未报告";
      const status = camera.available ? (camera.frame_available === false ? "已选择，等待画面" : "可用") : "当前不可用";
      const drops = Number(data.raw_camera_drops_by_source?.[camera.source] || 0) + Number(data.camera_source_gaps?.[camera.source] || 0);
      const stats = data.recording ? ` · 已保存 ${Number(data.raw_camera_frames_by_source?.[camera.source] || 0)} / 丢帧 ${drops}` : "";
      return `<span class="${camera.available ? "ok" : "warn"}">${camera.label || camera.source} · 设备 ${camera.index ?? "--"} · ${resolution} · ${status}${stats}</span>`;
    });
    $("dataset-source-summary").innerHTML = `<span>实际控制源：<b>${escapeHtml(datasetSourceLabel(source))}</b> · ${data.input_context?.connected ? "已连接" : "未连接"} · ${data.input_context?.output_mode === "impedance" ? "阻抗" : "CPV"}</span>${rows.join("")}`;
  }
  function renderDatasetContents() {
    $("dataset-content-summary").innerHTML = `<span><b>OSC输入</b>：逐条保存绝对TCP位姿、HOLD／停止／夹爪命令及接收结果，不采集设备原始事件</span><span><b>机器人状态</b>：目标 ${Number(state.dataset?.raw_robot_state_hz || 50)} Hz · <b>外部／腕部RGB</b>：各 ${Number(state.dataset?.raw_camera_hz || 20)} Hz，独立保存</span><span>相机可选；缺画面仍可采集，但不满足双RGB训练要求。15 Hz对齐、动作及H16留到后处理。</span>`;
  }
  function renderDataset() {
    const raw = state.dataset || {}; const data = datasetDetails(raw); const recording = raw.recording === true;
    const preview = recording ? data : datasetPreview();
    picoText("dataset-state", recording ? "采集中" : (data.status === "deleted" ? "已删除" : data.status === "completed" ? "已保存" : "未采集"));
    picoText("dataset-duration", `${Number(data.duration_s || 0).toFixed(1)} s`);
    const cameraHz = Number(raw.raw_camera_hz || 20), robotHz = Number(raw.raw_robot_state_hz || 50);
    const cameraRates = data.camera_effective_hz_by_source || {};
    picoText("dataset-frames", `外 ${Number(cameraRates.external || 0).toFixed(1)} / 腕 ${Number(cameraRates.wrist || 0).toFixed(1)} Hz · 各目标 ${cameraHz}`);
    picoText("dataset-robot-rate", `${data.raw_robot_states ?? 0} 帧 / ${Number(data.raw_robot_state_effective_hz || 0).toFixed(1)} Hz · 目标 ${robotHz}`);
    const cameraDrops = Number(data.raw_camera_drops || 0) + Object.values(data.camera_source_gaps || {}).reduce((sum, count) => sum + Number(count), 0);
    const robotDrops = Number(data.raw_robot_drops || 0) + Number(data.robot_revision_gaps || 0);
    picoText("dataset-drops", `相机 ${cameraDrops} / 状态 ${robotDrops} / 输入 ${Number(data.osc_input_gaps || 0)}`);
    picoText("dataset-inputs", `${Number(data.osc_input_count || 0)} 条 OSC 命令`);
    $("dataset-drops")?.classList.toggle("dataset-alert", cameraDrops + robotDrops + Number(data.osc_input_gaps || 0) > 0);
    $("dataset-frames")?.classList.toggle("dataset-alert", cameraDrops > 0 || recording && data.duration_s > 2 && (data.enabled_cameras || Object.keys(cameraRates)).some(source => Number(cameraRates[source] || 0) < cameraHz * .9));
    $("dataset-robot-rate")?.classList.toggle("dataset-alert", robotDrops > 0 || recording && data.duration_s > 2 && Number(data.raw_robot_state_effective_hz || 0) < robotHz * .9);
    picoText("dataset-rejected", data.rejected_samples ?? 0);
    picoText("dataset-backpressure", data.backpressure_drops ?? 0);
    picoText("dataset-bytes", datasetBytes(data.bytes_written));
    const quality = data.quality || {}; picoText("dataset-quality", recording ? "采集中" : quality.raw_valid === true ? "原始数据有效" : quality.raw_valid === false ? "原始数据异常" : "未评估");
    picoText("dataset-path", data.episode_dir || raw.dataset_root || "--");
    renderDatasetSources(preview); renderDatasetContents();
    const reasons = Object.entries(data.rejection_reasons || {}).map(([reason, count]) => `${reason} ${count}`).join("；");
    const feedback = data.last_error || (recording && reasons) || (recording ? `Episode ${String(data.episode_index ?? 0).padStart(6, "0")} 正在保存原始状态与OSC输入。` : data.status === "discarded_empty" ? "未取得原始图像、状态或OSC输入，空记录已清理。" : data.status === "failed" ? "原始数据审计未通过，已归档到 failed_episodes。" : data.status === "completed" ? "原始数据已保存；训练视图需离线生成。" : raw.input_context?.reason || "连接控制源后即可采集，相机可选。");
    const camerasMissing = Object.values(preview.camera_sources || {}).some(camera => !camera.available || camera.frame_available === false);
    const warning = (data.warnings || []).join("；") || (camerasMissing ? "相机画面缺失；仍可采集，但不满足双RGB训练要求。" : "");
    picoText("dataset-result", [warning, feedback].filter(Boolean).join(" "));
    $("dataset-result")?.classList.toggle("dataset-warning", Boolean(warning));
    const busy = state.datasetBusy;
    $("dataset-start") && ($("dataset-start").disabled = busy || recording || raw.input_context?.connected === false);
    $("dataset-stop") && ($("dataset-stop").disabled = busy || !recording);
    $("dataset-failed") && ($("dataset-failed").disabled = busy || !recording);
    ["dataset-task", "dataset-description"].forEach((id) => { if ($(id)) $(id).disabled = busy || recording; });
  }
  async function refreshDatasetState() { try { state.dataset = await api("/api/dataset/state"); renderDataset(); } catch (_) {} }
  async function startDataset() { state.datasetBusy = true; renderDataset(); try { state.dataset = await api("/api/dataset/start", "POST", { task: $("dataset-task")?.value || "", description: $("dataset-description")?.value || "" }, 10000); } catch (error) { state.dataset = { ...(state.dataset || {}), last_error: `开始失败：${error.message}` }; } finally { state.datasetBusy = false; renderDataset(); } }
  async function stopDataset(completed) { if (!completed && !window.confirm("该 Episode 将归档到 failed_episodes 且不会进入训练视图，确定继续吗？")) return; state.datasetBusy = true; renderDataset(); try { state.dataset = await api("/api/dataset/stop", "POST", { status: completed ? "completed" : "failed" }, 30000); } catch (error) { state.dataset = { ...(state.dataset || {}), last_error: `结束失败：${error.message}` }; } finally { state.datasetBusy = false; renderDataset(); } }

  async function startPico() {
    $("pico-start").disabled = true; phase("正在接入 PICO Adapter…");
    try {
      let current = session();
      if (current.state !== "ACTIVE") {
        const started = await api("/api/osc/session/start", "POST", { execution_mode: $("execution-mode").value, client_id: clientId, input_source: "pico" }, 10000);
        updateOscState(started.state, true); current = session();
      }
      state.pico = await api("/api/adapters/pico/connect", "POST", { session_id: current.id, client_id: clientId }, 10000);
       phase("PICO USB 接收器已启动；请运行 ADB 转发脚本并连接 APK。 "); render();
    } catch (error) { phase(`PICO 接入失败：${error.message}`, true); }
    finally { $("pico-start").disabled = false; }
  }

  async function stopPico() {
    try { state.pico = await api("/api/adapters/pico/disconnect", "POST", { reason: "Console disconnected PICO" }); updateOscState((await api("/api/osc/session/stop", "POST", { reason: "PICO Adapter disconnected" })).state); render(); }
    catch (error) { phase(`PICO 断开失败：${error.message}`, true); }
  }

  async function reconnectPicoUsb() {
    $("pico-reconnect").disabled = true; phase("正在恢复 PICO USB/ADB 转发…");
    try {
      state.pico = await api("/api/adapters/pico/reconnect-usb", "POST", {}, 10000);
      const result = state.pico.usb_reconnect || {};
      phase(result.ok ? "PICO USB 转发已恢复，等待头显自动重连。" : `PICO USB 恢复失败：${result.message || "未知错误"}`, !result.ok);
      render();
    } catch (error) { phase(`PICO USB 恢复失败：${error.message}`, true); }
    finally { renderPico(); }
  }

  function renderPi05() {
    const pi = state.pi05 || {}; const config = pi.config || {}; const cameras = config.cameras || {}; const model = config.model || {};
    if ($("pi05-external-index") && document.activeElement !== $("pi05-external-index")) $("pi05-external-index").value = cameras.external?.index ?? 0;
    if ($("pi05-wrist-index") && document.activeElement !== $("pi05-wrist-index")) $("pi05-wrist-index").value = cameras.wrist?.index ?? 1;
    const promptInput = $("pi05-prompt");
    const serverPrompt = model.prompt || pi.prompt || "";
    // Periodic telemetry refreshes must never overwrite a task the operator
    // has typed but not yet received an explicit save confirmation for.
    if (promptInput && !state.pi05PromptDirty && !state.pi05PromptSaving && document.activeElement !== promptInput) promptInput.value = serverPrompt;
    const submittedPrompt = String(pi.prompt || model.prompt || "").trim();
    const submittedPromptView = $("pi05-active-prompt");
    if (submittedPromptView) submittedPromptView.textContent = submittedPrompt ? `当前已提交给模型：${submittedPrompt}` : "当前已提交给模型：--";
    $("pi05-model-state").textContent = {CONNECTED:"已连接",DISCONNECTED:"未连接",CONNECTING:"连接中"}[pi.model_state] || "等待连接";
    $("pi05-run-state").textContent = pi.state || "IDLE";
    $("pi05-inference-ms").textContent = Number.isFinite(Number(pi.inference_ms)) ? `${Number(pi.inference_ms).toFixed(0)} ms` : "--";
    $("pi05-chunk-length").textContent = String(pi.chunk_sequence || 0);
    $("pi05-executed").textContent = String(pi.executed_steps || 0);
    const firstTarget = pi.decoded_first_target;
    $("pi05-action-first").textContent = firstTarget ? `P [${firstTarget.position_m.map((value) => Number(value).toFixed(3)).join(", ")}] · Q [${firstTarget.orientation_xyzw.map((value) => Number(value).toFixed(3)).join(", ")}]` : "等待推理结果";
    const base = pi.inference_base_tcp;
    $("pi05-chunk-base").textContent = base ? `起点 P [${base.position_m.map((value) => Number(value).toFixed(3)).join(", ")}]` : "起点 TCP --";
    const gripDiagnostic = pi.gripper_ratio_diagnostic;
    const boundaryMessage = gripDiagnostic?.status === "boundary_normalized"
      ? `夹爪比例边界归一化：第 ${Number(gripDiagnostic.action_index) + 1} 行 ${Number(gripDiagnostic.raw_ratio).toFixed(6)} → ${Number(gripDiagnostic.command_ratio).toFixed(3)}（允许预测范围 ${Number(gripDiagnostic.accepted_min ?? -gripDiagnostic.tolerance).toFixed(4)}～${Number(gripDiagnostic.accepted_max ?? 1 + gripDiagnostic.tolerance).toFixed(4)}）`
      : "";
    $("pi05-rejection").textContent = pi.last_rejection || boundaryMessage;
    const chunkRows = $("pi05-action-chunk-rows");
    if (chunkRows) {
      const rows = Array.isArray(pi.action_chunk) ? pi.action_chunk.slice(0, 5) : [];
      chunkRows.textContent = rows.length ? rows.map((row, index) => {
        if (!Array.isArray(row) || row.length !== 7) return `${String(index).padStart(2, "0")}  无效动作行`;
        const values = row.map((value) => Number(value));
        return `${String(index).padStart(2, "0")}  Δp [${values.slice(0, 3).map((v) => v.toFixed(4)).join(", ")}]  Δr [${values.slice(3, 6).map((v) => v.toFixed(4)).join(", ")}]  g ${values[6].toFixed(3)}`;
      }).join("\n") : "等待推理结果";
    }
    const diagnostics = pi.websocket_diagnostics || {};
    const diagnosticView = $("pi05-websocket-diagnostic");
    if (diagnosticView) {
      const last = diagnostics.last_event || "等待连接诊断";
      const input = diagnostics.last_input;
      const frameText = input ? ` · RGB ${input.external_rgb} / ${input.wrist_rgb} · state ${input.state}` : "";
      diagnosticView.textContent = `WebSocket：连接 ${diagnostics.connect_successes || 0}/${diagnostics.connect_attempts || 0} · 断开 ${diagnostics.disconnects || 0} · Ping失败 ${diagnostics.ping_failures || 0} · 推理失败 ${diagnostics.inference_failures || 0} · ${last}${frameText}`;
    }
    const result = $("pi05-result"); if (result) result.textContent = state.pi05PromptNotice || "";
    $("pi05-external-preview").textContent = pi.camera_ready ? "模型输入 224 × 224 RGB" : "等待画面";
    $("pi05-wrist-preview").textContent = pi.camera_ready ? "模型输入 224 × 224 RGB" : "等待画面";
    refreshPi05Frames();
    if ($("pi05-cameras")) $("pi05-cameras").disabled = pi.state === "RUNNING";
    $("pi05-start").disabled = pi.execution_enabled === true || !pi.camera_ready;
    $("pi05-stop").disabled = pi.execution_enabled !== true;
    $("pi05-start").textContent = "开始推理控制";
    $("pi05-stop").textContent = "停止推理控制";
    window.NeroInferencePanel.render(pi,{osc:state.osc,startupError:state.pi05StartupError});
    if (inferenceStartup.busy) {
      $("pi05-start").disabled = true;
      $("pi05-stop").disabled = false;
      $("pi05-start").textContent = "正在准备控制…";
      $("pi05-stop").textContent = "取消启动";
      if (result) result.textContent = inferenceStartup.message;
    }
  }

  function cameraConfigBody() {
    const prefix = selectedAdapter() === "pico" ? "pico" : "pi05";
    const saved = state.cameras?.config || state.pi05?.config?.cameras || {};
    const index = (source, fallback) => {
      const value = $(`${prefix}-${source}-index`)?.value;
      return value == null || value === "" ? Number(saved[source]?.index ?? fallback) : Number(value);
    };
    return { cameras: {
      external: { index: index("external", 0), width: 640, height: 480 },
      wrist: { index: index("wrist", 1), width: 640, height: 480 },
    }};
  }

  async function loadSharedCameras() {
    const selectionVersion = state.cameraSelectionVersion || 0;
    try {
      const [result, cameras] = await Promise.all([api("/api/cameras/list", "GET", undefined, 12000), api("/api/cameras/state", "GET", undefined, 12000)]); state.pi05Cameras = result.cameras || []; state.cameras = cameras;
      // A slow initial device request must not overwrite a just-selected
      // RealSense entry with the configuration it observed before the click.
      if (selectionVersion !== (state.cameraSelectionVersion || 0)) return;
      const config = cameras.config || {}; const fill = (id, selected) => { const select = $(id); if (!select) return; select.innerHTML = state.pi05Cameras.map((camera) => `<option value="${Number(camera.index)}">${Number(camera.index)} · ${String(camera.name || "Camera")}</option>`).join("") || `<option value="${selected}">${selected} · 未检测到相机</option>`; select.value = String(selected); select.onchange = scheduleSharedCameraActivation; };
      ["pi05-external-index", "pico-external-index"].forEach((id) => fill(id, config.external?.index ?? 0));
      ["pi05-wrist-index", "pico-wrist-index"].forEach((id) => fill(id, config.wrist?.index ?? 1));
    } catch (error) { const result = $("pi05-result"); if (result) result.textContent = `相机列表读取失败：${error.message}`; }
  }

  function refreshPi05Frames() {
    if ((selectedAdapter() !== "pi05" && selectedAdapter() !== "pico") || !state.cameras?.ready) return;
    const sources = state.cameras?.sources || {};
    ["pi05", "pico"].forEach((prefix) => ["external", "wrist"].forEach((source) => {
      const image = $(`${prefix}-${source}-frame`); const details = sources[source] || {};
      if (!image || !details.frame_available) return;
      const stamp = String(details.timestamp_monotonic_ns || state.cameras.frame_version || 0);
      if (!stamp || image.dataset.cameraStamp === stamp) return;
      image.dataset.cameraStamp = stamp;
      image.src = `/api/cameras/frame/${source}.jpg?v=${encodeURIComponent(stamp)}`;
      image.classList.add("ready");
    }));
  }

  async function pollSharedCameraFrames() {
    if ((selectedAdapter() !== "pi05" && selectedAdapter() !== "pico") || state.cameraRefreshBusy) return;
    state.cameraRefreshBusy = true;
    try {
      // Inference status already carries live frame metadata. Avoid repeated
      // driver-property queries which hold the observation camera cache lock.
      if (selectedAdapter() === "pi05" && state.pi05?.execution_enabled && state.pi05?.camera) {
        state.cameras = state.pi05.camera;
      } else {
        state.cameras = await api("/api/cameras/state", "GET", undefined, 900);
      }
      refreshPi05Frames();
    } catch (_) {
      // Keep the last successful preview visible while a camera is warming up.
    } finally {
      state.cameraRefreshBusy = false;
    }
  }

  function clearSharedCameraFrames() {
    ["pi05", "pico"].forEach((prefix) => ["external", "wrist"].forEach((source) => {
      const image = $(`${prefix}-${source}-frame`); if (!image) return;
      image.removeAttribute("src"); image.classList.remove("ready"); delete image.dataset.cameraStamp;
    }));
  }

  function scheduleSharedCameraActivation() {
    state.cameraSelectionVersion = (state.cameraSelectionVersion || 0) + 1;
    clearTimeout(state.cameraActivationTimer);
    state.cameraActivationTimer = setTimeout(() => { void activateSharedCameras(); }, 120);
  }

  function nextOscSequence() {
    // OSC requires a strictly increasing sequence, not consecutive integers.
    // Use the local clock as a fresh-session floor so an in-flight response
    // or a delayed status snapshot can never roll this browser backward.
    state.oscSequence = Math.max(state.oscSequence + 1, Date.now());
    return state.oscSequence;
  }

  function activateWebAdapter(binding) {
    const current = session();
    if (current.state !== "ACTIVE" || current.client_id !== clientId) return phase(`WebAdapter 输入已拦截：${permissionReason()}`, true);
    state.webAdapterActive = true;
    state.webBinding = binding;
    state.webAdapterSessionId = current.id;
    state.webAdapterEpoch = state.osc?.authority?.control_epoch;
    resetInput();
    render();
  }

  function velocity() {
    const axis = (positive, negative) => (state.keys.has(positive) ? 0.5 : 0) - (state.keys.has(negative) ? 0.5 : 0);
    const result = [state.xy[0], state.xy[1], axis("KeyW", "KeyS"), axis("KeyE", "KeyQ"), axis("KeyF", "KeyR"), axis("KeyD", "KeyA")];
    if (state.sticks.get("right")?.pointerId != null) {
      if (state.rightMode === "zy") {
        result[2] = -state.right[1];
        result[5] = state.right[0];
      } else {
        result[3] = state.right[0];
        result[4] = -state.right[1];
      }
    }
    return result.map((item) => Math.max(-1, Math.min(1, finite(item))));
  }

  function eulerFromQuat([x, y, z, w]) {
    const roll=Math.atan2(2*(w*x+y*z),1-2*(x*x+y*y));
    const pitch=Math.asin(Math.max(-1,Math.min(1,2*(w*y-z*x))));
    const yaw=Math.atan2(2*(w*z+x*y),1-2*(y*y+z*z));
    return [roll,pitch,yaw];
  }

  function resetInput() {
    for (const entry of state.sticks.values()) {
      entry.pointerId = null;
      entry.knob.style.transform = "translate(-50%, -50%)";
    }
    state.xy = [0, 0];
    state.right = [0, 0];
    state.keys.clear();
    updateInputView();
  }

  function updateInputView() {
    const names = ["X", "Y", "Z", "Roll", "Pitch", "Yaw"];
    const output = $("input-readout");
    const pose = state.osc?.command?.target_tcp;
    if (!pose?.position_m || !pose?.orientation_xyzw) {
      if (output) output.textContent = "--";
      return;
    }
    const values = [...pose.position_m, ...eulerFromQuat(pose.orientation_xyzw)];
    if (output) output.textContent = values.map((value, index) => `${names[index]} ${value.toFixed(3)}`).join(" · ");
  }

  function updateRightLabels() {
    const element = $("right-label");
    if (!element) return;
    element.innerHTML = state.rightMode === "zy"
      ? "<span>Yaw−</span><span>Z+</span><span>Yaw+</span><span>Z−</span>"
      : "<span>Roll−</span><span>Pitch+</span><span>Roll+</span><span>Pitch−</span>";
  }

  function backendPhase() {
    const transport = state.osc?.transport || {};
    const broker = state.osc?.authority || {};
    const osc = state.osc || {};
    const action = osc.active_action;
    if (broker.hardware_mode === "FAULT" || broker.arm_writer === "SAFETY" || broker.safety_state === "FAULT" || osc.diagnostics?.trajectory_state === "FAULT") {
      return `FAULT · ${transport.reason || broker.reason || osc.diagnostics?.trajectory_brake_reason || "安全停车"}`;
    }
    if (broker.arm_writer === "MODE_TRANSITION") return "MODE_TRANSITION";
    if (action?.type) return `${String(action.type).toUpperCase()} · 执行中`;
    if (broker.servo_mode) return broker.servo_mode;
    if (osc.session?.state === "ACTIVE") return osc.execution?.accepting_targets ? "ACTIVE · OSC 已就绪" : "ACTIVE · 等待 OSC";
    return broker.hardware_mode || "IDLE";
  }

  const mountLabels = { table: "桌面安装（−Z）", side: "侧面安装（−X）", custom: "自定义（已有配置）" };
  const impedanceGainKeys = ["kp", "kd"];
  let impedanceSettingsSaving = false;
  const editedImpedanceGains = new Set();
  const workspaceAxes = ["x", "y", "z"];
  let workspaceDraftMount = null;
  let workspaceEdited = false;

  function renderImpedanceSettings() {
    const display = $("gravity-settings");
    if (!display) return;
    const settings = state.osc?.impedance?.gravity_settings;
    const vector = settings?.base_gravity_m_s2;
    display.textContent = vector
      ? `当前：${mountLabels[settings.mount] || "安装方式未知"} · 基座重力 [${vector.map(value => value.toFixed(2)).join(", ")}] m/s² · ${settings.tool_profile === "agx_gripper" ? "AGX 夹爪 " + settings.tool_mass_kg.toFixed(2) + " kg" : settings.tool_profile}`
      : settings?.error || "等待重力配置";
    const authority = state.osc?.authority;
    const canSave = !impedanceSettingsSaving && session().state === "IDLE"
      && authority?.hardware_mode === "HOLD" && ["HOLDING", "SUSPENDED"].includes(authority.servo_mode)
      && authority.feedback_fresh && authority.safety_state === "NORMAL";
    for (const mount of ["table", "side"]) {
      const button = $(`gravity-${mount}`);
      const selected = settings?.mount === mount;
      button.setAttribute("aria-pressed", String(selected));
      button.disabled = !canSave || selected;
    }
    const gainsAvailable = impedanceGainKeys.every(key => Array.isArray(settings?.[key]) && settings[key].length === 7);
    for (const key of impedanceGainKeys) {
      const input = $(`impedance-${key}`);
      if (gainsAvailable && !editedImpedanceGains.has(key)) {
        const values = settings[key];
        const shared = values.every(value => value === values[0]);
        input.value = shared ? values[0] : "";
        input.placeholder = shared ? "" : "各关节当前值不同";
      }
      input.disabled = !canSave || !gainsAvailable;
    }
    $("impedance-gains-save").disabled = !canSave || !gainsAvailable;
    const workspace = state.osc?.workspace;
    const mount = settings?.mount;
    const workspaceReady = ["side", "table"].includes(mount) && workspace?.min_xyz_m?.length === 3
      && workspace?.max_xyz_m?.length === 3;
    if (mount !== workspaceDraftMount) {
      workspaceDraftMount = mount;
      workspaceEdited = false;
    }
    if ($("workspace-mount")) {
      $("workspace-mount").textContent = mountLabels[mount] || "请选择安装方式";
      for (const [point, coordinates] of [["a", workspace?.min_xyz_m], ["b", workspace?.max_xyz_m]]) {
        workspaceAxes.forEach((axis, index) => {
          const input = $(`workspace-${point}-${axis}`);
          if (!workspaceEdited) input.value = workspaceReady ? coordinates[index] : "";
          input.disabled = !canSave || !workspaceReady;
        });
      }
      $("workspace-save").disabled = !canSave || !workspaceReady;
    }
  }

  async function saveImpedanceSettings(path, payload) {
    if (impedanceSettingsSaving) return;
    impedanceSettingsSaving = true;
    renderImpedanceSettings();
    const savingWorkspace = path === "/api/osc/workspace";
    const message = $(savingWorkspace ? "workspace-result" : "impedance-settings-result");
    try {
      const result = await api(path, "POST", payload);
      if (result.state) updateOscState(result.state);
      else if (state.osc?.impedance && result.gravity_settings) state.osc.impedance.gravity_settings = result.gravity_settings;
      if (payload.kp) editedImpedanceGains.clear();
      if (savingWorkspace) workspaceEdited = false;
      message.textContent = savingWorkspace ? "已保存到当前安装方式，围栏已更新。"
        : payload.direction ? "已切换安装方式，并载入对应的工作空间。" : "已保存。下次开启阻抗时生效。";
      if (result.state) drawWorkspace(state.osc);
    } catch (error) {
      message.textContent = `保存失败：${error.message}`;
    } finally {
      impedanceSettingsSaving = false;
      renderImpedanceSettings();
    }
  }

  function hardwareWorkspaceWarning(mode) {
    if (mode !== "hardware" || state.osc?.authority?.feedback_fresh !== true) return "";
    const pose = state.osc?.transport?.hardware_feedback?.tcp_pose?.position_m;
    const workspace = state.osc?.workspace;
    if (!pose?.every(Number.isFinite) || pose.length !== 3 ||
        workspace?.min_xyz_m?.length !== 3 || workspace?.max_xyz_m?.length !== 3) return "";
    const outside = pose.flatMap((value, index) => {
      const lower = index === 2 && Number.isFinite(workspace.min_tcp_z_m)
        ? Math.max(workspace.min_tcp_z_m, workspace.min_xyz_m[2]) : workspace.min_xyz_m[index];
      const upper = workspace.max_xyz_m[index];
      return value < lower || value > upper
        ? [`${"XYZ"[index]} = ${value.toFixed(3)} m（允许 ${lower.toFixed(3)} 到 ${upper.toFixed(3)} m）`] : [];
    });
    return outside.length
      ? `末端已超出工作区：${outside.join("、")}。请用示教模式移回工作区，切回 HOLD 后连接网页摇杆。`
      : "";
  }

  function requestIntent() {
    const current = session();
    if (!state.webAdapterActive || current.state !== "ACTIVE" || current.client_id !== clientId) return;
    const axes = velocity();
    const moving = axes.some(value => Math.abs(value) > 1e-6);
    if (!moving && !state.intentGesture) return;

    // Release bypasses the normal in-flight request. The sequence prevents a
    // delayed nonzero request from reviving a released gesture.
    const releasing = !moving && state.intentMoving;
    if (!releasing && state.intentBusy) return;
    const sequence = Math.max(state.intentSequence + 1, Date.now() * 1000);
    state.intentSequence = sequence;
    if (moving && !state.intentMoving) state.intentGesture = sequence;
    state.intentMoving = moving;
    state.intentBusy = sequence;
    const generation = state.requestGeneration;
    const gesture = state.intentGesture;
    void api("/api/adapters/web/intent", "POST", {
      session_id: current.id, client_id: clientId, binding: state.webBinding, sequence, gesture, axes,
      scale: Number($("scale")?.value || 1),
    }, 150).then(result => {
      if (!result?.ok) throw new Error(result?.reason || "OSC 未接受摇杆意图");
    }).catch(error => {
      if (generation !== state.requestGeneration || gesture !== state.intentGesture) return;
      if (moving && state.intentMoving) {
        resetInput();
        requestIntent();
      }
      phase(`摇杆输入已停止：${error.message}`, true);
    }).finally(() => {
      if (state.intentBusy === sequence) state.intentBusy = false;
    });
  }

  function attachStick(name) {
    const element = $(`${name}-stick`);
    const knob = $(`${name}-knob`);
    if (!element || !knob) return;
    const entry = { element, knob, pointerId: null };
    state.sticks.set(name, entry);
    const update = (event) => {
      const rect = element.getBoundingClientRect();
      let x = (event.clientX - rect.left) / rect.width * 2 - 1;
      let y = (event.clientY - rect.top) / rect.height * 2 - 1;
      const length = Math.hypot(x, y);
      if (length > 1) { x /= length; y /= length; }
      if (name === "xy") state.xy = [x, y]; else state.right = [x, y];
      knob.style.transform = `translate(calc(-50% + ${x * 68}px), calc(-50% + ${y * 68}px))`;
      updateInputView();
      requestIntent();
    };
    element.addEventListener("pointerdown", (event) => {
      const warning = hardwareWorkspaceWarning(session().execution_mode || $("execution-mode")?.value);
      if (warning) {
        phase(warning, true);
        return;
      }
      if (!state.webAdapterActive || entry.pointerId != null) return;
      if (event.button !== 0) return;
      event.preventDefault();
      entry.pointerId = event.pointerId;
      element.setPointerCapture?.(event.pointerId);
      update(event);
    });
    element.addEventListener("pointermove", (event) => {
      if (event.pointerId === entry.pointerId) { event.preventDefault(); update(event); }
    });
    const release = (event) => {
      if (event.pointerId !== entry.pointerId) return;
      entry.pointerId = null;
      if (name === "xy") state.xy = [0, 0]; else state.right = [0, 0];
      knob.style.transform = "translate(-50%, -50%)";
      updateInputView();
      requestIntent();
    };
    element.addEventListener("pointerup", release);
    element.addEventListener("pointercancel", release);
    element.addEventListener("lostpointercapture", release);
  }

  function rotationFromQuat(orientation) {
    if (!Array.isArray(orientation) || orientation.length !== 4) return null;
    const values = orientation.map(Number);
    if (!values.every(Number.isFinite)) return null;
    const [x, y, z, w] = values;
    const norm = Math.hypot(x, y, z, w);
    if (!Number.isFinite(norm) || norm < 1e-9) return null;
    const nx = x / norm;
    const ny = y / norm;
    const nz = z / norm;
    const nw = w / norm;
    return [
      [1 - 2 * (ny * ny + nz * nz), 2 * (nx * ny - nz * nw), 2 * (nx * nz + ny * nw)],
      [2 * (nx * ny + nz * nw), 1 - 2 * (nx * nx + nz * nz), 2 * (ny * nz - nx * nw)],
      [2 * (nx * nz - ny * nw), 2 * (ny * nz + nx * nw), 1 - 2 * (nx * nx + ny * ny)],
    ];
  }

  const defaultWorkspaceView = { yaw: -.78, pitch: .60 };
  const workspaceView = { ...defaultWorkspaceView };
  const axisColors = ["#ff817a", "#59d9a2", "#78bdf0"];
  // Align the camera's vertical with the base axis opposing gravity.
  function workspaceViewCoordinates([x, y, z], side) {
    return side ? [-z, y, x] : [x, y, z];
  }
  function drawWorkspace(osc) {
    if (!ctx || !canvas) return;
    const { width, height } = canvas;
    ctx.clearRect(0, 0, width, height);
    const hardware = osc?.transport?.hardware_feedback || {};
    const shadow = osc?.session?.state === "ACTIVE" && osc.session.execution_mode === "shadow";
    const simulated = osc?.diagnostics?.pink?.tcp || {};
    const actual = shadow ? (osc.execution?.measured_tcp_pose || simulated) : hardware.tcp_pose;
    const validPoint = point => Array.isArray(point) && point.length === 3 && point.every(Number.isFinite);
    const position = validPoint(actual?.position_m) ? actual.position_m : null;
    const target = osc?.command?.target_tcp;
    const links = (shadow ? simulated.link_positions_m : hardware.link_positions_m) || [];
    const workspace = osc?.workspace || {};
    const side = osc?.impedance?.gravity_settings?.mount === "side";
    const min = workspace.min_xyz_m || [-.45, -.15, 0];
    const max = workspace.max_xyz_m || [.45, .60, .70];
    const floor = workspace.min_tcp_z_m ?? min[2];
    const viewMin = [Math.min(min[0], 0), Math.min(min[1], 0), Math.min(floor, 0)];
    const viewMax = max.map(value => Math.max(value, 0));
    const [centerX, centerY, centerZ] = viewMin.map((value, index) => value / 2 + viewMax[index] / 2);
    const span = Math.max(...viewMin.map((value, index) => viewMax[index] - value), .1);
    const distance = span * 2.6;
    const focal = Math.min(width, height) * 1.75;
    const cy = Math.cos(workspaceView.yaw), sy = Math.sin(workspaceView.yaw);
    const cp = Math.cos(workspaceView.pitch), sp = Math.sin(workspaceView.pitch);
    const project = ([worldX, worldY, worldZ]) => {
      const [x, y, elevation] = workspaceViewCoordinates(
        [worldX - centerX, worldY - centerY, worldZ - centerZ], side);
      const horizontal = cy * x + sy * y;
      const away = -sy * x + cy * y;
      const depth = distance + cp * away - sp * elevation;
      const scale = focal / Math.max(depth, .25 * distance);
      return { x: width / 2 + scale * horizontal, y: height * .50 - scale * (sp * away + cp * elevation), depth, scale };
    };
    const line = (a, b, color, thickness = 1, dash = []) => {
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = thickness; ctx.lineCap = "round"; ctx.setLineDash(dash);
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke(); ctx.restore();
    };
    const label = (name, point, color, dx = 0, dy = 0) => {
      ctx.save(); ctx.font = "bold 12px Consolas, monospace";
      ctx.lineWidth = 3; ctx.strokeStyle = "#091113"; ctx.fillStyle = color;
      ctx.strokeText(name, point.x + dx, point.y + dy);
      ctx.fillText(name, point.x + dx, point.y + dy); ctx.restore();
    };
    const dot = (p, radius, fill, outline) => {
      ctx.save(); ctx.beginPath(); ctx.arc(p.x, p.y, radius, 0, Math.PI * 2);
      if (fill) { ctx.fillStyle = fill; ctx.fill(); }
      if (outline) { ctx.strokeStyle = outline; ctx.lineWidth = 2; ctx.stroke(); }
      ctx.restore();
    };

    const groundPoint = (u, v) => side
      ? [min[0], min[1] + (max[1] - min[1]) * u, floor + (max[2] - floor) * v]
      : [min[0] + (max[0] - min[0]) * u, min[1] + (max[1] - min[1]) * v, floor];
    const ground = [[0, 0], [1, 0], [1, 1], [0, 1]].map(([u, v]) => project(groundPoint(u, v)));
    ctx.beginPath();
    ground.forEach((p, i) => i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y));
    ctx.closePath(); ctx.fillStyle = "#132327"; ctx.fill();
    for (let i = 0; i <= 8; i++) {
      line(project(groundPoint(i / 8, 0)), project(groundPoint(i / 8, 1)), "#365257");
      line(project(groundPoint(0, i / 8)), project(groundPoint(1, i / 8)), "#365257");
    }
    const origin = [0, 0, 0];
    for (let i = 0; i < 3; i++) {
      const end = origin.map((v, j) => v + (i === j ? .11 : 0));
      line(project(origin), project(end), axisColors[i], 2);
      label("XYZ"[i], project(end), axisColors[i], 5, -4);
    }

    const points = links.map(p => validPoint(p) ? project(p) : null);
    const objects = [];
    if (validPoint(workspace.min_xyz_m) && validPoint(workspace.max_xyz_m)) {
      const top = max[2];
      const box = [floor, top].flatMap(z => [
        [min[0], min[1], z], [max[0], min[1], z], [max[0], max[1], z], [min[0], max[1], z],
      ]).map(project);
      const faces = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];
      for (const indices of faces) {
        const face = indices.map(i => box[i]);
        objects.push({ depth: face.reduce((sum, point) => sum + point.depth, 0) / 4, draw: () => {
          ctx.save(); ctx.beginPath(); ctx.moveTo(face[0].x, face[0].y);
          face.slice(1).forEach(point => ctx.lineTo(point.x, point.y));
          ctx.closePath(); ctx.fillStyle = "rgba(83, 194, 222, .075)"; ctx.fill();
          ctx.strokeStyle = "rgba(110, 216, 238, .65)"; ctx.lineWidth = 1.2; ctx.stroke(); ctx.restore();
        } });
      }
    }
    for (let i = 1; i < points.length; i++) {
      const a = points[i - 1], b = points[i];
      if (!a || !b) continue;
      const tool = i === 8;
      const weight = Math.max(5, .035 * (a.scale + b.scale) / 2) * (tool ? .55 : 1);
      objects.push({ depth: (a.depth + b.depth) / 2, draw: () => {
        line(a, b, "#071012", weight + 4);
        line(a, b, tool ? "#a1b9bb" : "#4d888c", weight);
        line({ x: a.x - 1, y: a.y - 2 }, { x: b.x - 1, y: b.y - 2 },
          tool ? "#d6e3e1" : "#94c8c6", weight * .33);
      } });
    }
    for (let i = 1; i <= 7 && i < points.length; i++) {
      const p = points[i], center = links[i], axes = hardware.joint_axes?.[i - 1];
      if (!p) continue;
      objects.push({ depth: p.depth - .001, draw: () => {
        dot(p, Math.max(4, .013 * p.scale), "#203b40", "#a9d3cf");
        if (!shadow && axes?.length === 2 && axes.every(validPoint)) {
          const ring = Array.from({ length: 21 }, (_, step) => {
            const angle = step * Math.PI / 10;
            return project(center.map((v, j) => v + .027 * (Math.cos(angle) * axes[0][j] + Math.sin(angle) * axes[1][j])));
          });
          for (let j = 1; j < ring.length; j++) line(ring[j - 1], ring[j], "#72bab8", 1.5);
        }
      } });
    }
    objects.sort((a, b) => b.depth - a.depth).forEach(object => object.draw());

    // Some NERO joint pairs share a center. Label each member without moving its geometry.
    for (let i = 1; i <= 7 && i < points.length; i++) {
      const p = points[i], prior = points[i - 1];
      if (!p) continue;
      const overlap = prior && Math.hypot(p.x - prior.x, p.y - prior.y) < 10;
      label(`J${i}`, p, "#c3dddc", overlap ? -24 : 10, overlap ? 16 : -9);
    }

    const drawPose = (pose, solid) => {
      if (!validPoint(pose?.position_m)) return;
      const p = project(pose.position_m);
      const color = solid ? "#59d9a2" : "#f0c56a";
      dot(p, solid ? 7 : 9, solid ? color : null, solid ? "#132327" : color);
      const rotation = rotationFromQuat(pose.orientation_xyzw) || (shadow ? pose.rotation : null);
      if (rotation) axisColors.forEach((axisColor, i) => {
        const end = pose.position_m.map((value, j) => value + .055 * rotation[j][i]);
        line(p, project(end), axisColor, 2, solid ? [] : [4, 3]);
      });
      label(solid ? "TCP" : "目标", p, color, 10, solid ? 18 : -11);
    };
    if (position && validPoint(target?.position_m)) line(project(position), project(target.position_m), "#8b7950", 1, [4, 4]);
    drawPose(actual, true);
    drawPose(target, false);
    if (!position) label("等待实测位姿", { x: 16, y: height - 18 }, "#9fb6b3");
  }

  function bindWorkspaceView() {
    if (!canvas) return;
    let drag = null;
    const orbit = (dx, dy) => {
      workspaceView.yaw = (workspaceView.yaw + dx) % (2 * Math.PI);
      workspaceView.pitch = (workspaceView.pitch + dy) % (2 * Math.PI);
      drawWorkspace(state.osc);
    };
    canvas.addEventListener("pointerdown", event => {
      if (event.button !== 0) return;
      drag = { id: event.pointerId, x: event.clientX, y: event.clientY };
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener("pointermove", event => {
      if (drag?.id !== event.pointerId) return;
      orbit((event.clientX - drag.x) * .009, (event.clientY - drag.y) * .009);
      drag = { id: event.pointerId, x: event.clientX, y: event.clientY };
    });
    canvas.addEventListener("lostpointercapture", () => { drag = null; });
    canvas.addEventListener("dblclick", () => {
      Object.assign(workspaceView, defaultWorkspaceView);
      drawWorkspace(state.osc);
    });
    canvas.addEventListener("keydown", event => {
      const change = { ArrowLeft: [-.14, 0], ArrowRight: [.14, 0], ArrowUp: [0, .14], ArrowDown: [0, -.14] }[event.key];
      if (change) {
        event.preventDefault();
        orbit(...change);
      }
    });
  }

  function render() {
    const currentSession = session();
    if (state.webAdapterActive && (currentSession.state !== "ACTIVE" || currentSession.client_id !== clientId ||
        currentSession.id !== state.webAdapterSessionId || state.osc?.authority?.control_epoch !== state.webAdapterEpoch)) {
      resetWebAdapter();
    }
    const osc = state.osc || {};
    const outputSwitch = osc.output_switch || {};
    for (const mode of ["cpv", "impedance"]) {
      const button = $(`output-${mode}`);
      if (!button) continue;
      button.disabled = state.outputModeBusy || !outputSwitch.allowed;
      button.setAttribute("aria-pressed", String((osc.output_mode || "cpv") === mode));
      button.classList.toggle("primary", (osc.output_mode || "cpv") === mode);
      button.title = outputSwitch.reason || "选择下一次启动的输出模式，不自动运动";
    }
    const mitVelocity = osc.transport?.last_cpv_dispatch?.mit_sent_reference?.v_des_rad_s;
    const mitTracking = osc.output_mode === "impedance" && osc.diagnostics?.trajectory_state === "RUNNING"
      && mitVelocity?.length === 7 && mitVelocity.every(Number.isFinite);
    if ($("output-mode-note")) $("output-mode-note").textContent =
      `当前选择：${osc.output_mode === "impedance" ? "阻抗控制" : "原控制 CPV"}。` +
      (outputSwitch.reason || "停稳后可选择；切换结束旧会话，再次连接时从实测姿态启动。") +
      (mitTracking ? ` MIT 最近一批 |v_des| 最大值：${Math.max(...mitVelocity.map(Math.abs)).toFixed(3)} rad/s。` : "") +
      (outputSwitch.selection_error ? ` ${outputSwitch.selection_error}` : "");
    renderImpedanceSettings();
    const broker = osc.authority || {};
    const transport = osc.transport || {};
    const command = osc.command || {};
    const execution = osc.execution || {};
    const hardwareFeedback = transport.hardware_feedback || {};
    const current = session();
    const diagnostic = osc.diagnostics || {};
    const timing = diagnostic.timing || {};
    const executionFeedbackAge = finite(execution.feedback_age_s, NaN);
    const hardwareFeedbackAge = finite(hardwareFeedback.feedback_age_s, NaN);
    const timingFeedbackAge = finite(timing.feedback_age_s, NaN);
    const feedbackAgeS = Number.isFinite(executionFeedbackAge) ? executionFeedbackAge : Number.isFinite(timingFeedbackAge) ? timingFeedbackAge : hardwareFeedbackAge;
    // A successful /api/status response already proves that the service is
    // online. This flag describes only the USB-CAN robot transport.
    badge("connection", transport.connected ? "\u786c\u4ef6\u5df2\u8fde\u63a5" : "\u786c\u4ef6\u672a\u8fde\u63a5", transport.connected ? "ok" : "warn");
    const adapterName = selectedAdapter() === "pi05" ? "模型推理" : selectedAdapter() === "pico" ? "PICO 4 Ultra" : "WebAdapter";
    const modeLabel = current.state === "ACTIVE" ? `${adapterName} + ${isShadowSession(current) ? "影子" : "真机"}` : "未接入";
    badge("osc-mode", modeLabel, current.state === "ACTIVE" && isShadowSession(current) ? "ok" : current.state === "ACTIVE" ? "warn" : "neutral");
    badge("session-state", current.state || "IDLE", current.state === "ACTIVE" ? "ok" : "neutral");
    const hardwareControlActive = current.state === "ACTIVE" && !isShadowSession(current);
    badge("output-mode-badge", `控制器 ${osc.output_mode === "impedance" ? "阻抗" : "CPV"}`, hardwareControlActive ? "warn" : "ok");
    badge("safety-state", `安全 ${broker.safety_state || diagnostic.trajectory_state || "--"}`, broker.safety_state === "FAULT" ? "fault" : "neutral");
    badge("writer-state", `Writer ${broker.arm_writer || "--"}`, broker.arm_writer === "SERVO" ? "ok" : "neutral");
    badge("servo-state", `Servo ${broker.servo_mode || "--"}`, broker.servo_mode === "TRACKING" ? "ok" : "neutral");
    const inputStatus = execution.accepting_targets ? "WebAdapter 已就绪" : current.state === "ACTIVE" ? "等待 OSC 输入权限" : "WebAdapter 未接入";
    const livePhase = backendPhase();
    phase(state.last_error || livePhase || inputStatus, Boolean(state.last_error));
    $("solver-badge").textContent = osc.solver?.running ? "求解器在线" : "求解器空闲";
    $("solver-badge").className = `badge ${osc.solver?.running ? "ok" : "neutral"}`;
    const displayedHardwareAge = Number.isFinite(hardwareFeedbackAge) ? hardwareFeedbackAge : feedbackAgeS;
    badge("status-age", Number.isFinite(displayedHardwareAge) ? `反馈 ${Math.round(displayedHardwareAge * 1000)} ms` : "反馈 --",
      hardwareControlActive || !transport.can_health?.ok ? "warn" : "ok");
    $("control-mode").textContent = `${broker.hardware_mode || "DISCONNECTED"} · ${broker.control_role || "NONE"}`;
    $("controller-mode").textContent = controllerModeLabel(hardwareFeedback.arm_status?.ctrl_mode);
    $("active-action").textContent = osc.active_action?.type || "无";
    $("reason").textContent = transport.reason || diagnostic.safety_gate?.reason || diagnostic.trajectory_brake_reason || "--";
    const grip = osc.gripper || {};
    $("gripper-width-value").textContent = grip.width_m == null ? "--" : `${fixed(grip.width_m * 1000, 1)} mm`;
    $("gripper-force").textContent = grip.force_n == null ? "--" : `${fixed(grip.force_n, 2)} N`;
    $("gripper-driver").textContent = grip.status?.foc_status?.driver_enable_status ? "已使能" : "--";
    const formatAbsolutePose = (pose) => {
      const position = pose?.position_m;
      const orientation = pose?.orientation_xyzw;
      if (!Array.isArray(position) || position.length !== 3 || !Array.isArray(orientation) || orientation.length !== 4) return "--";
      const rpy = eulerFromQuat(orientation).map((value) => `${value.toFixed(3)} rad`);
      return `位置 [${position.map((value) => `${Number(value).toFixed(3)} m`).join(", ")}] · RPY [${rpy.join(", ")}]`;
    };
    const hardwarePose = hardwareFeedback.tcp_pose || execution.measured_tcp_pose || null;
    $("tcp-pose-values").textContent = formatAbsolutePose(hardwarePose);
    const cpv = transport.cpv_parameters?.values || {};
    const cpvSummary = (name, unit) => {
      const values = Array.isArray(cpv[name]) ? cpv[name].map(Number).filter(Number.isFinite) : [];
      if (!values.length) return "--";
      const min = Math.min(...values); const max = Math.max(...values);
      return `${min === max ? fixed(min, 3) : `${fixed(min, 3)}–${fixed(max, 3)}`} ${unit}`;
    };
    $("hardware-cpv-cv").textContent = cpvSummary("cv", "rad/s");
    $("hardware-cpv-acc").textContent = cpvSummary("acc", "rad/s²");
    $("hardware-cpv-dcc").textContent = cpvSummary("dcc", "rad/s²");
    renderOscTuning();
    renderCpvProfile();
    const hardwareSource = hardwareFeedback.tcp_source || "none";
    const feedbackAgeMs = Number.isFinite(hardwareFeedbackAge) ? hardwareFeedbackAge : executionFeedbackAge;
    const feedbackSourceText = {
      sdk_tcp_from_leader_fk: "SDK TCP · Leader FK",
      sdk_tcp_from_follower_fk: "SDK TCP · 实测关节 FK",
      sdk_tcp_from_follower_feedback: "SDK TCP · Follower",
    }[hardwareSource] || "反馈未就绪";
    badge("hardware-feedback-source", feedbackSourceText, hardwarePose ? "ok" : "neutral");
    const feedbackNote = $("hardware-feedback-note");
    if (feedbackNote) feedbackNote.textContent = Number.isFinite(feedbackAgeMs)
      ? `${hardwareFeedback.joint_feedback_source === "leader" ? "FREEDRIVE · Leader 关节反馈" : "SDK 只读硬件反馈"} · 反馈龄期 ${Math.round(feedbackAgeMs * 1000)} ms`
      : "等待 OSC 控制循环发布有效反馈样本";
    const referenceLine = $("tcp-reference-readout");
    if (referenceLine) referenceLine.textContent = `实测 TCP（同一采样）：${formatAbsolutePose(execution.measured_tcp_pose)} · 目标 TCP（同一采样）：${formatAbsolutePose(command.target_tcp)}`;
    const joints = hardwareFeedback.joint_angles_rad || execution.measured_joint_state_rad || [];
    $("joints").innerHTML = joints.map((value, index) => `<div><span>J${index + 1}</span><strong>${fixed(value * 180 / Math.PI, 2)}°</strong></div>`).join("") || "<span class='muted'>无关节反馈</span>";
    $("input-age").textContent = Number.isFinite(finite(current.last_input_age_s, NaN)) ? `${fixed(current.last_input_age_s, 2)} s` : "--";
    $("loop-rate").textContent = String(diagnostic.loop_count ?? "--");
    $("cpv-count").textContent = String(execution.output_count ?? 0);
    if ($("cpv-count").previousElementSibling) $("cpv-count").previousElementSibling.textContent = "OSC 输出批次";
    $("condition").textContent = Number.isFinite(finite(diagnostic.pink?.condition_number, NaN)) ? fixed(diagnostic.pink.condition_number, 1) : "--";
    $("period-ms").textContent = Number.isFinite(finite(timing.actual_dt_s, NaN)) ? `${fixed(timing.actual_dt_s * 1000, 1)} ms` : "--";
    $("solver-age").textContent = Number.isFinite(finite(timing.solver_age_s, NaN)) ? `${fixed(timing.solver_age_s * 1000, 0)} ms` : "--";
    $("feedback-age").textContent = Number.isFinite(feedbackAgeS) ? `${fixed(feedbackAgeS * 1000, 0)} ms` : "--";
    // The headline error is deliberately physical/plant feedback against the
    // target bound to the same OSC sample, never Pink's predicted FK error.
    const tcpError = diagnostic.measured_tracking_error || diagnostic.tcp_error || {};
    $("tcp-position-error").textContent = Number.isFinite(finite(tcpError.position_norm_m, NaN)) ? `${fixed(tcpError.position_norm_m * 1000, 1)} mm` : "--";
    $("tcp-orientation-error").textContent = Number.isFinite(finite(tcpError.orientation_angle_rad, NaN)) ? `${fixed(tcpError.orientation_angle_rad * 180 / Math.PI, 1)}°` : "--";
    $("gate-state").textContent = timing.gate_limited === true ? "限速" : timing.gate_ok === true ? "通过" : timing.gate_ok === false ? "拒绝" : "--";
    $("trajectory-state").textContent = diagnostic.trajectory_state || "--";
    const source = execution.observed_source || "--";
    $("observed-source").textContent = source === "simulated_cpv_feedback" ? "影子反馈模拟" : source === "measured_can_feedback" ? "CAN 实测" : "--";
    const jointTargetError = execution.joint_target_error || {};
    $("joint-target-error").textContent = Number.isFinite(finite(jointTargetError.max_abs_rad, NaN)) ? `${fixed(jointTargetError.max_abs_rad * 180 / Math.PI, 2)}°` : "--";
    const active = current.state === "ACTIVE";
    // A visibility change or a recoverable request error deliberately clears
    // only this browser's adapter state.  The OSC session may still be
    // ACTIVE and owned by this client, so keep a path to re-anchor/reconnect
    // instead of stranding the UI behind a disabled button.
    $("start").disabled = state.connecting || current.state === "STARTING" || (active && state.webAdapterActive);
    $("start").textContent = active && !state.webAdapterActive ? "重新接入 WebAdapter" : "接入 WebAdapter";
    $("stop").disabled = !active;
    if ($("reanchor")) {
      $("reanchor").disabled = !active || diagnostic.trajectory_state === "BRAKING" || diagnostic.trajectory_state === "FAULT";
      $("reanchor").textContent = state.webAdapterActive ? "重锚定 WebAdapter" : "初始化 WebAdapter";
    }
    $("start").textContent = active && !state.webAdapterActive ? "重新连接网页摇杆" : "连接网页摇杆";
    $("stop").textContent = "断开网页摇杆";
    if ($("reanchor")) $("reanchor").textContent = "重新对齐摇杆";
    const picoLine = $("pico-connection");
    document.querySelector(".intent-readout span")?.replaceChildren("OSC 当前目标 TCP");
    if (picoLine) picoLine.textContent = hardwareWorkspaceWarning(current.execution_mode || $("execution-mode")?.value) ||
      "服务端按固定周期将摇杆输入转换为目标 TCP。";
    updateInputView();
    $("hold").disabled = !transport.connected;
    $("freedrive").disabled = !transport.connected;
    // Reset is served by the independent localhost watchdog and sends no
    // robot command. It must remain available precisely when the backend is
    // disconnected, initializing, or stuck.
    $("reset-control").disabled = Date.now() < state.resetPendingUntil;
    drawWorkspace(osc);
    renderHierarchy(osc, broker, transport, hardwareFeedback, diagnostic, current);
    renderPi05();
    renderPico();
    renderDataset();
    renderCameraControls();
  }

  async function refresh(includeAuxiliary = true) {
    if (state.refreshBusy) return;
    state.refreshBusy = true;
    const generation = state.requestGeneration;
    const resetPending = Date.now() < state.resetPendingUntil;
    const statusTimeout = resetPending ? 5000 : 900;
    try {
      const requests = [api("/api/osc/state", "GET", undefined, statusTimeout)];
      if (includeAuxiliary) {
        requests.push(
          api("/api/pi05/state", "GET", undefined, statusTimeout),
        );
      }
      const results = await Promise.allSettled(requests);
      if (generation !== state.requestGeneration) return;
      const oscResult = results[0];
      if (oscResult.status === "fulfilled") {
        updateOscState(oscResult.value);
      }
      if (includeAuxiliary) {
        const pi05Result = results[1];
        const pi05 = pi05Result?.status === "fulfilled" ? pi05Result.value : null;
        const previousPi05At = Number(state.pi05?.updated_at || 0);
        if (pi05 && Number(pi05.updated_at || 0) >= previousPi05At) state.pi05 = pi05;
      }
      if (resetPending) {
        state.resetPendingUntil = 0;
        $("maintenance-result").textContent = "\u63a7\u5236\u670d\u52a1\u5df2\u6062\u590d\u3002";
      }
      render();
    } catch (error) {
      if (Date.now() < state.resetPendingUntil) {
        phase("控制服务正在重启…");
        return;
      }
      if (generation === state.requestGeneration) phase(`服务不可用：${error.message}`, true);
    } finally {
      state.refreshBusy = false;
    }
  }

  async function refreshPicoState() {
    // PICO input arrives at up to 90 Hz. Do not put this poll behind the
    // 50 Hz OSC state request: that request owns refreshBusy and can starve
    // every auxiliary PICO refresh indefinitely.
    if (state.picoRefreshBusy) return;
    state.picoRefreshBusy = true;
    const sequence = ++state.picoRefreshSequence;
    try {
      const pico = await api("/api/adapters/pico/state", "GET", undefined, 1000);
      if (sequence !== state.picoRefreshSequence) return;
      state.pico = pico;
      renderPico();
    } catch (_) {
      // Keep the last good PICO snapshot visible while a single poll fails.
    } finally {
      state.picoRefreshBusy = false;
    }
  }

  async function connectWebAdapter() {
    if (state.connecting) return;
    const warning = hardwareWorkspaceWarning($("execution-mode").value);
    if (warning) {
      phase(warning, true);
      return;
    }
    resetWebAdapter();
    const generation = state.requestGeneration;
    state.connecting = true;
    $("start").disabled = true;
    phase("正在接入 WebAdapter…");
    const executionMode = $("execution-mode").value;
    try {
      const result = await api("/api/osc/session/start", "POST", { execution_mode: executionMode, client_id: clientId, input_source: "web" }, 10000);
      if (generation !== state.requestGeneration) return;
      const osc = result.state;
      // A control-service restart resets state_sequence to zero.  This is a
      // fresh authoritative response to the user's explicit connect action,
      // so it must replace any snapshot from the previous process instance.
      updateOscState(osc, true);
      if (osc?.session?.state === "ACTIVE" && result.web_binding) {
        activateWebAdapter(result.web_binding);
        phase("WebAdapter 已接入 OSC", false);
      } else {
        phase("WebAdapter 未接入 OSC", true);
      }
      render();
      await refresh();
    } catch (error) {
      if (generation !== state.requestGeneration) return;
      phase(`WebAdapter 接入失败：${error.message}`, true);
      await refresh();
    } finally {
      state.connecting = false;
      render();
    }
  }

  async function disconnectWebAdapter() {
    const current = session();
    const binding = state.webBinding;
    resetWebAdapter();
    const generation = state.requestGeneration;
    try {
      const result = await api("/api/osc/session/stop", "POST", { reason: "WebAdapter disconnected", session_id: current.id, client_id: clientId, binding });
      if (generation !== state.requestGeneration) return;
      updateOscState(result.state); render();
    } catch (error) {
      if (generation === state.requestGeneration) phase(`WebAdapter 断开失败：${error.message}`, true);
    }
  }

  function pi05ConfigBody() {
    return { model: { prompt: $("pi05-prompt")?.value || "" }, cameras: {
      external: { index: Number($("pi05-external-index")?.value), width: 640, height: 480 },
      wrist: { index: Number($("pi05-wrist-index")?.value), width: 640, height: 480 },
    }};
  }

  async function commitPi05Prompt() {
    const prompt = $("pi05-prompt")?.value?.trim() || "";
    if (!prompt) {
      state.pi05PromptNotice = "任务文本不能为空。";
      renderPi05();
      return;
    }
    const revision = (state.pi05PromptRevision || 0) + 1;
    state.pi05PromptRevision = revision;
    state.pi05PromptSaving = true;
    state.pi05PromptDirty = true;
    state.pi05PromptNotice = "正在保存任务文本…";
    renderPi05();
    try {
      const confirmed = await api("/api/pi05/config", "POST", { model: { prompt } }, 5000);
      if (revision !== state.pi05PromptRevision) return;
      const savedPrompt = String(confirmed?.config?.model?.prompt || confirmed?.prompt || "").trim();
      if (savedPrompt !== prompt) throw new Error("服务返回的任务文本与提交值不一致");
      state.pi05 = confirmed;
      state.pi05PromptDirty = false;
      state.pi05PromptNotice = "任务文本已保存；当前及下次重启后的 模型推理都会使用它。";
      if ($("pi05-prompt")) $("pi05-prompt").value = savedPrompt;
      renderPi05();
    } catch (error) {
      if (revision !== state.pi05PromptRevision) return;
      state.pi05PromptNotice = `任务文本保存失败：${error.message}`;
      renderPi05();
    } finally {
      if (revision === state.pi05PromptRevision) state.pi05PromptSaving = false;
    }
  }

  async function refreshPi05State() {
    if (selectedAdapter() !== "pi05") return;
    try {
      const pi05 = await api("/api/pi05/state", "GET", undefined, 1200);
      if (Number(pi05?.updated_at || 0) >= Number(state.pi05?.updated_at || 0)) state.pi05 = pi05;
      renderPi05();
    } catch (_) {
      // The regular combined refresh renders the connection error state.
    }
  }

  async function activateSharedCameras() {
    const request = (state.cameraActivationRequest || 0) + 1;
    state.cameraActivationRequest = request;
    const config = cameraConfigBody();
    clearSharedCameraFrames();
    try {
      await api("/api/cameras/config", "POST", config);
      if (request !== state.cameraActivationRequest) return;
      const cameras = await api("/api/cameras/activate", "POST", {} , 10000);
      if (request !== state.cameraActivationRequest) return;
      state.cameras = cameras;
      renderPi05();
    } catch (error) { phase(`公共相机接入失败：${error.message}`, true); await refresh(); }
  }

  async function deactivateSharedCameras() {
    try {
      state.cameras = await api("/api/cameras/deactivate", "POST", {}, 10000);
      clearSharedCameraFrames();
      render();
    } catch (error) { phase(`关闭相机失败：${error.message}`, true); }
  }

  function renderCameraControls() {
    const ready = Boolean(state.cameras?.ready);
    ["pi05", "pico"].forEach((scope) => {
      const status = $(`camera-power-${scope}`); if (status) status.textContent = ready ? "相机已打开" : "相机已关闭";
      const open = $(`camera-open-${scope}`), close = $(`camera-close-${scope}`);
      if (open) open.disabled = ready; if (close) close.disabled = !ready;
    });
  }

  const inferenceStartup = window.NeroInferenceStartup.create();
  async function startPi05() {
    if (inferenceStartup.busy || !window.NeroInferencePanel.canStart()) return;
    state.pi05StartupError = null;
    try {
      const desiredPrompt = ($("pi05-prompt")?.value || "").trim();
      const existing = state.pi05?.config;
      const config = existing?.model?.prompt === desiredPrompt ? null : {model:{prompt:desiredPrompt}};
      const started = await inferenceStartup.run({api,clientId,mode:$("execution-mode").value,
        context:() => `${state.requestGeneration}|${$("input-adapter").value}|${$("execution-mode").value}`,
        session,acceptOsc:value => updateOscState(value,true),acceptPi:value => { state.pi05 = value; },
        progress:text => { phase(text); renderPi05(); },changed:() => renderPi05(),
        config});
      if (!started) return;
      const current = session();
      phase(current.execution_mode === "shadow"
        ? "影子推理控制已开始，模型动作交给虚拟机械臂执行"
        : "真机推理控制已开始，模型动作交给 OSC 执行");
      render();
    } catch (error) {
      state.pi05StartupError = `模型推理启动失败：${error.message}`;
      phase(state.pi05StartupError, true);
      await refresh();
      renderPi05();
    }
  }

  async function stopPi05() {
    if (inferenceStartup.busy) { inferenceStartup.cancel(); renderPi05(); }
    try {
      state.pi05 = await api("/api/pi05/stop", "POST", { reason: "operator stopped pi05 adapter" });
      state.pi05StartupError = null;
      phase("控制已停止，动作预览继续"); render();
    } catch (error) {
      state.pi05StartupError = `停止确认失败：${error.message}；请重试停止`;
      phase(state.pi05StartupError, true);
      await refresh(); renderPi05();
    }
  }

  function stopWebAdapterForPageExit(reason) {
    // This handler belongs solely to the browser joystick.  PICO has its own
    // deadman and gateway watchdog; hiding the browser while using the PICO
    // headset must not inject a second, unrelated OSC stop request.
    if (!state.webAdapterActive) return;
    const current = session();
    if (current.state === "ACTIVE" && current.client_id === clientId && current.id) {
      const stop = { reason, session_id: current.id, client_id: clientId, binding: state.webBinding };
      const payload = JSON.stringify(stop);
      const body = new Blob([payload], { type: "application/json" });
      // Page lifecycle handlers cannot rely on pending promises completing.
      // sendBeacon keeps the OSC HOLD request alive while the document is
      // being hidden or discarded, so a hidden tab never leaves a live arm
      // session that its throttled timers can no longer maintain.
      if (!navigator.sendBeacon("/api/osc/session/stop", body)) {
        void api("/api/osc/session/stop", "POST", stop, 1500).catch(() => {});
      }
    }
    resetWebAdapter();
  }

  async function heartbeat() {
    const current = session();
    if (state.heartbeatBusy || current.state !== "ACTIVE" || current.client_id !== clientId || !current.id) return;
    state.heartbeatBusy = true;
    const generation = state.requestGeneration;
    try {
      const result = await api("/api/osc/session/heartbeat", "POST", {
        session_id: current.id,
        client_id: clientId,
      }, 3000);
      if (generation !== state.requestGeneration || current.id !== session().id) return;
      const osc = result?.state;
      if (!osc) return;
      updateOscState(osc);
      render();
      state.heartbeatFailures = 0;
    } catch (error) {
      if (generation !== state.requestGeneration || current.id !== session().id) return;
      phase(`OSC 会话心跳失败：${error.message}`, true);
      state.heartbeatFailures += 1;
      if (state.heartbeatFailures >= 2) {
        // Do not leave an ACTIVE backend session after this browser has lost
        // the ability to renew its ownership lease.  The endpoint performs
        // the official output-to-Follower/HOLD handoff and returns a fresh UI
        // snapshot that makes reconnect immediately available.
        resetWebAdapter();
        const stopGeneration = state.requestGeneration;
        try {
          const result = await api("/api/osc/session/stop", "POST", { reason: "WebAdapter heartbeat lost" }, 3000);
          if (stopGeneration !== state.requestGeneration) return;
          updateOscState(result.state);
          render();
        } catch (stopError) {
          phase(`WebAdapter 安全断开失败：${stopError.message}`, true);
          void refresh();
        }
      }
    } finally {
      state.heartbeatBusy = false;
    }
  }

  function renderHierarchy(osc, broker, transport, robot, diagnostic, current) {
    const cards = document.querySelectorAll(".layer-card");
    if (cards.length >= 4) {
      const copy = [
        ["CONTROL SUPERVISOR", "控制监督", "会话 · 运行模式 · 安全 · 反馈"],
        ["ARM WRITE AUTHORITY", "唯一写入权", "当前谁可以写入 ARM"],
        ["CONTINUOUS MOTION", "连续运动", "伺服阶段 · 实际执行通道"],
        ["NERO BACKEND", "NERO 后端", "硬件模式 · 控制角色 · 反馈"],
      ];
      cards.forEach((card, index) => {
        const [label, title, note] = copy[index];
        const name = card.querySelector(".layer-name");
        const heading = card.querySelector("h2");
        const paragraph = card.querySelector(".layer-copy p:last-child");
        if (name) name.textContent = label;
        if (heading) heading.textContent = title;
        if (paragraph) paragraph.textContent = note;
      });
    }
    const sessionText = current.state ? `${current.state} · ${current.mode || "--"}` : "IDLE";
    const phase = $("phase-result");
    if (phase) phase.textContent = sessionText;
    const writer = $("writer-state");
    if (writer) writer.textContent = broker.arm_writer || "NONE";
    const epoch = $("servo-state");
    if (epoch) {
      const label = epoch.parentElement?.querySelector("span");
      if (label) label.textContent = "Epoch";
      epoch.textContent = broker.control_epoch == null ? "--" : String(broker.control_epoch);
    }
    const motion = $("solver-badge");
    if (motion) {
      motion.textContent = `${broker.servo_mode || "SUSPENDED"} · ${broker.command_stream || "NONE"}`;
      motion.className = `badge ${broker.servo_mode === "TRACKING" ? "ok" : "neutral"}`;
    }
    const backend = $("control-mode");
    if (backend) backend.textContent = `${broker.hardware_mode || "DISCONNECTED"} · ${broker.control_role || "NONE"}`;
    const modeLabel = cards[3]?.querySelector(".layer-value span");
    if (modeLabel) modeLabel.textContent = "Hardware / Role";
    const authorityLabel = cards[1]?.querySelector(".layer-value span");
    if (authorityLabel) authorityLabel.textContent = "Writer / Epoch";
    const motionLabel = cards[2]?.querySelector(".layer-value span");
    if (motionLabel) motionLabel.textContent = "Servo / Stream";
    void osc; void transport; void robot; void diagnostic;
  }

  function permissionReason() {
    const current = session();
    const broker = state.osc?.authority || {};
    const diagnostic = state.osc?.diagnostics || {};
    if (current.state !== "ACTIVE") return "会话未处于 ACTIVE";
    if (current.client_id !== clientId) return "会话属于其他客户端";
    if (broker.hardware_mode === "FAULT" || diagnostic.trajectory_state === "FAULT") return `FAULT · ${broker.reason || diagnostic.trajectory_brake_reason || "轨迹故障"}`;
    if (state.osc?.execution?.accepting_targets !== true) return "后端未开启 OSC 输入权限";
    if (!isShadowSession(current) && broker.servo_mode !== "TRACKING") return `等待进入 ${broker.servo_mode || "TRACKING"}`;
    if (diagnostic.trajectory_state !== "RUNNING") return `等待轨迹恢复（${diagnostic.trajectory_state || "unknown"}）`;
    return "";
  }

  bindWorkspaceView();
  attachStick("xy");
  for (const key of impedanceGainKeys) {
    $(`impedance-${key}`).oninput = () => editedImpedanceGains.add(key);
  }
  $("gravity-table").onclick = () => saveImpedanceSettings("/api/osc/base-gravity", { direction: [0, 0, -1] });
  $("gravity-side").onclick = () => saveImpedanceSettings("/api/osc/base-gravity", { direction: [-1, 0, 0] });
  $("workspace-form")?.addEventListener("input", () => { workspaceEdited = true; });
  $("workspace-form")?.addEventListener("submit", event => {
    event.preventDefault();
    if ($("workspace-save").disabled) return;
    const point = name => workspaceAxes.map(axis => $(`workspace-${name}-${axis}`).valueAsNumber);
    void saveImpedanceSettings("/api/osc/workspace", {
      mount: workspaceDraftMount, point_a_m: point("a"), point_b_m: point("b"),
    });
  });
  $("impedance-gains-form").onsubmit = (event) => {
    event.preventDefault();
    if ($("impedance-gains-save").disabled) return;
    const gains = Object.fromEntries(impedanceGainKeys
      .map(key => [key, Array(7).fill($(`impedance-${key}`).valueAsNumber)]));
    void saveImpedanceSettings("/api/osc/impedance-gains", gains);
  };
  attachStick("right");
  buildPi05Card();
  window.NeroInferencePanel.initialize(api, (value) => { state.pi05 = value; renderPi05(); }, phase);
  buildPicoCard();
  buildDatasetCard();
  void loadSharedCameras();
  $("input-adapter")?.addEventListener("change", async () => {
    applyAdapterSelection();
  });
  $("execution-mode")?.addEventListener("change", async () => {
    resetWebAdapter();
    const current = session();
    if (current.state === "ACTIVE" && current.client_id === clientId) {
      try {
        // The execution mode belongs to the OSC session. Recreate the
        // session so changing the selector cannot leave a stale shadow
        // session while the UI says hardware mode.
        await api("/api/pi05/stop", "POST", { reason: "execution mode changed" }).catch(() => {});
        await api("/api/osc/session/stop", "POST", { reason: "execution mode changed" });
        const result = await api("/api/osc/session/start", "POST", { execution_mode: $("execution-mode").value, client_id: clientId, input_source: selectedAdapter() }, 10000);
        updateOscState(result.state, true);
        phase($("execution-mode").value === "hardware" ? "已切换为真机模式，请点击开始自动控制" : "已切换为影子模式");
      } catch (error) {
        phase(`控制模式切换失败：${error.message}`, true);
      }
    }
    render();
  });
  for (const mode of ["cpv", "impedance"]) {
    $(`output-${mode}`)?.addEventListener("click", () => selectOutputMode(mode));
  }
  $("right-mode")?.addEventListener("change", () => {
    // Changing the axis mapping must not clear the active joystick or the
    // accumulated relative TCP pose. Only the interpretation of the right
    // stick changes; the current target remains continuous across the switch.
    state.rightMode = $("right-mode").value;
    updateRightLabels();
    updateInputView();
    if (state.webAdapterActive) requestIntent();
  });
  $("scale")?.addEventListener("input", () => { $("scale-value").textContent = `${Math.round(Number($("scale").value) * 100)}%`; });
  window.addEventListener("keydown", (event) => { if (!state.webAdapterActive || !keys.has(event.code) || event.repeat || ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return; event.preventDefault(); state.keys.add(event.code); requestIntent(); });
  window.addEventListener("keyup", (event) => { if (!keys.has(event.code)) return; event.preventDefault(); state.keys.delete(event.code); requestIntent(); });
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "hidden") stopWebAdapterForPageExit("WebAdapter page hidden");
  });
  window.addEventListener("blur", () => stopWebAdapterForPageExit("WebAdapter window lost focus"));
  window.addEventListener("pagehide", () => stopWebAdapterForPageExit("WebAdapter page unload"));
  $("start").onclick = connectWebAdapter;
  $("stop").onclick = disconnectWebAdapter;
  $("pi05-cameras")?.addEventListener("click", activateSharedCameras);
  $("pi05-prompt")?.addEventListener("input", () => {
    state.pi05PromptDirty = true;
    state.pi05PromptNotice = "任务文本已修改，点击“保存任务文本”后才会提交给模型。";
    renderPi05();
  });
  $("pi05-prompt-save")?.addEventListener("click", () => { void commitPi05Prompt(); });
  $("pi05-start")?.addEventListener("click", startPi05);
  $("pi05-stop")?.addEventListener("click", stopPi05);
  $("pico-start")?.addEventListener("click", startPico);
  $("pico-reconnect")?.addEventListener("click", reconnectPicoUsb);
  $("pico-stop")?.addEventListener("click", stopPico);
  $("pico-rebase")?.addEventListener("click", resetPicoAnchor);
  $("pico-translation-gain")?.addEventListener("input", () => renderPicoSensitivity(state.pico || {}));
  $("pico-rotation-gain")?.addEventListener("input", () => renderPicoSensitivity(state.pico || {}));
  $("pico-translation-gain")?.addEventListener("change", submitPicoSensitivity);
  $("pico-rotation-gain")?.addEventListener("change", submitPicoSensitivity);
  $("pico-mapping-apply")?.addEventListener("click", submitPicoMapping);
  ["pico-position-axis-x", "pico-position-axis-y", "pico-position-axis-z", "pico-orientation-axis-x", "pico-orientation-axis-y", "pico-orientation-axis-z"].forEach((id) => $(id)?.addEventListener("change", () => {
    state.picoMappingDraft = { positionChoices: mappingChoices("position"), orientationChoices: mappingChoices("orientation") };
    try {
      mappingFromChoices("position");
      mappingFromChoices("orientation", (state.pico?.mapping || {}).orientation_axis_map);
      state.picoMappingInvalid = false; state.picoMappingStatus = "";
    } catch (error) {
      state.picoMappingInvalid = true; state.picoMappingStatus = error.message;
    }
    render();
  }));
  $("pico-mapping-default")?.addEventListener("click", () => {
    const mapping = (state.pico || {}).mapping || {}; const recommended = [["position", mapping.recommended_position_axis_map], ["orientation", mapping.recommended_orientation_axis_map]];
    if (recommended.some(([, matrix]) => !Array.isArray(matrix))) { picoText("pico-mapping-status", "等待后端返回固定推荐矩阵。"); return; }
    recommended.forEach(([kind, matrix]) => {
      const visibleMatrix = kind === "orientation" ? rotationAxisMap(matrix) : matrix;
      ["x", "y", "z"].forEach((axis, index) => { const select = $(`pico-${kind}-axis-${axis}`); if (select) select.value = axisChoice(visibleMatrix[index]); });
    });
    state.picoMappingDraft = { positionChoices: mappingChoices("position"), orientationChoices: mappingChoices("orientation") };
    state.picoMappingInvalid = false; state.picoMappingStatus = "";
    render();
  });
  $("dataset-start")?.addEventListener("click", startDataset);
  $("dataset-stop")?.addEventListener("click", () => stopDataset(true));
  $("dataset-failed")?.addEventListener("click", () => stopDataset(false));
  ["pi05", "pico"].forEach((scope) => {
    $(`camera-open-${scope}`)?.addEventListener("click", activateSharedCameras);
    $(`camera-close-${scope}`)?.addEventListener("click", deactivateSharedCameras);
  });
  const oscCommand = async (type, payload = {}) => {
    const current = session();
    const generation = state.requestGeneration;
    const sequence = nextOscSequence();
    const result = await api("/api/osc/command", "POST", { session_id: current.id, client_id: clientId, sequence, type, payload });
    return generation === state.requestGeneration ? result : { ...result, state: null };
  };
  $("hold").onclick = () => { resetWebAdapter(); $("hold").disabled = true; oscCommand("hold", { reason: "operator requested HOLD" }).then((result) => { updateOscState(result.state); render(); }).catch((error) => phase(`HOLD失败：${error.message}`, true)); };
  $("freedrive").onclick = () => {
    // Clear the local UI only.  FREEDRIVE must not first submit a zero
    // osc intent, because that would start a P1 servo braking path before
    // the dedicated direct Leader transition reaches the backend.
    resetWebAdapter();
    $("freedrive").disabled = true;
    oscCommand("freedrive", { reason: "operator requested FREEDRIVE" })
      .then((result) => { updateOscState(result.state); render(); })
      .catch((error) => phase(`FREEDRIVE失败：${error.message}`, true));
  };
  $("gripper-open").onclick = () => oscCommand("gripper", { mode: "open", force_n: Number($("gripper-force-input").value) });
  $("gripper-grip").onclick = () => oscCommand("gripper", { mode: "grip", force_n: Number($("gripper-force-input").value) });
  $("gripper-position").onclick = () => oscCommand("gripper", { mode: "position", width_m: Number($("gripper-width-input").value) / 1000, force_n: Number($("gripper-force-input").value) });
  $("apply-cpv-profile").onclick = () => void applyCpvProfile();
  $("read-cpv-profile").onclick = () => void applyCpvProfile(true);
  $("reset-control").onclick = async () => {
    try {
      state.resetPendingUntil = Date.now() + 10000;
      $("reset-control").disabled = true;
      $("maintenance-result").textContent = "\u6b63\u5728\u8bf7\u6c42\u670d\u52a1\u91cd\u7f6e\u2026";
      try {
        // Prefer the independent watchdog. If it has not started, the main
        // HTTP process can still launch the same external hard-reset helper.
        await api("http://127.0.0.1:8767/api/reset", "POST", {}, 1500);
      } catch (_) {
        await api("/api/control/reset", "POST", {}, 1500);
      }
      $("maintenance-result").textContent = "\u91cd\u7f6e\u5df2\u63d0\u4ea4\uff0c\u6b63\u5728\u7b49\u5f85\u670d\u52a1\u6062\u590d\u3002";
      phase("\u63a7\u5236\u670d\u52a1\u6b63\u5728\u91cd\u542f\u2026");
      void reloadWhenControlServiceReturns();
    } catch (error) {
      state.resetPendingUntil = 0;
      $("reset-control").disabled = false;
      $("maintenance-result").textContent = `\u91cd\u7f6e\u5931\u8d25\uff1a${error.message}`;
    }
  };
  $("apply-osc-tuning").onclick = applyOscTuning;
  $("reload-osc-tuning").onclick = () => renderOscTuning(true);
  updateRightLabels();
  updateInputView();
  applyAdapterSelection();
  refresh();
  void refreshPicoState();
  // OSC state is cached and published without an SDK read, so the console
  // can consume the same 50 Hz state cadence as the servo loop.
  setInterval(() => { void refresh(false); }, 20);
  setInterval(() => { void refresh(true); }, 500);
  setInterval(() => { void refreshPicoState(); }, 100);
  setInterval(() => { void refreshPi05State(); }, 200);
  setInterval(() => { void refreshDatasetState(); }, 500);
  setInterval(() => { void pollSharedCameraFrames(); }, 200);
  setInterval(heartbeat, 1000);
  setInterval(requestIntent, 40);
})();
