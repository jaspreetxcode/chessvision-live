(() => {
  const PIECE_GLYPHS = {
    P: "♙", N: "♘", B: "♗", R: "♖", Q: "♕", K: "♔",
    p: "♟", n: "♞", b: "♝", r: "♜", q: "♛", k: "♚",
  };

  const DEFAULT_CORNERS = [
    [0.12, 0.08],
    [0.88, 0.08],
    [0.88, 0.92],
    [0.12, 0.92],
  ];

  const state = {
    activeMatch: null,
    selectedLivePly: null,
    selectedSquareLive: null,
    ws: null,
    mediaStream: null,
    selectedDeviceId: "",
    facingMode: "environment",
    frameTimer: null,
    wsFrameInFlight: false,
    localCamTimer: null,
    localCamBusy: false,
    calibrating: false,
    draggingCornerIdx: -1,
    pendingCorners: [],
    corners: DEFAULT_CORNERS.map((c) => [...c]),
    sensitivity: 1.1,
    autoDemoTimer: null,

    // Review state
    reviewMatch: null,
    reviewPly: 0,

    // Puzzles state
    puzzles: [],
    puzzleIndex: 0,
    puzzleSelectedSq: null,
    puzzleSolvedCurrent: false,
  };

  const $ = (id) => document.getElementById(id);

  async function api(path, options = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    if (!res.ok) {
      let msg = `Request failed (${res.status})`;
      try {
        const err = await res.json();
        msg = err.detail || msg;
      } catch (_) {}
      throw new Error(msg);
    }
    return res.json();
  }

  function parseFenPlacement(fen) {
    const [placement, turn] = fen.split(" ");
    const rows = placement.split("/");
    const grid = [];
    for (let r = 0; r < 8; r++) {
      const row = [];
      for (const ch of rows[r]) {
        if (/\d/.test(ch)) {
          for (let k = 0; k < Number(ch); k++) row.push(null);
        } else {
          row.push(ch);
        }
      }
      grid.push(row);
    }
    return { grid, turn: turn || "w" };
  }

  function squareName(fileIdx, rankIdx) {
    return "abcdefgh"[fileIdx] + String(rankIdx + 1);
  }

  function renderChessboard(container, fen, options = {}) {
    const {
      orientation = "white",
      lastMoveUci = null,
      selectedSquare = null,
      onSquareClick = null,
    } = options;

    const { grid } = parseFenPlacement(fen);
    const fromSq = lastMoveUci ? lastMoveUci.slice(0, 2) : null;
    const toSq = lastMoveUci ? lastMoveUci.slice(2, 4) : null;

    container.innerHTML = "";
    for (let displayRow = 0; displayRow < 8; displayRow++) {
      for (let displayCol = 0; displayCol < 8; displayCol++) {
        const rankIdx = orientation === "white" ? 7 - displayRow : displayRow;
        const fileIdx = orientation === "white" ? displayCol : 7 - displayCol;
        const sqName = squareName(fileIdx, rankIdx);
        const fenRow = 7 - rankIdx;
        const pieceChar = grid[fenRow][fileIdx];
        const isLight = (fileIdx + rankIdx) % 2 === 1;

        const sqEl = document.createElement("div");
        sqEl.className = `sq ${isLight ? "light" : "dark"}`;
        if (sqName === fromSq || sqName === toSq) sqEl.classList.add("last-move");
        if (sqName === selectedSquare) sqEl.classList.add("selected");

        if (displayCol === 0) {
          const rankLabel = document.createElement("span");
          rankLabel.className = "coord-rank";
          rankLabel.textContent = String(rankIdx + 1);
          sqEl.appendChild(rankLabel);
        }
        if (displayRow === 7) {
          const fileLabel = document.createElement("span");
          fileLabel.className = "coord-file";
          fileLabel.textContent = "abcdefgh"[fileIdx];
          sqEl.appendChild(fileLabel);
        }

        if (pieceChar) {
          const span = document.createElement("span");
          const isWhite = pieceChar === pieceChar.toUpperCase();
          span.className = `piece ${isWhite ? "white" : "black"}`;
          span.textContent = PIECE_GLYPHS[pieceChar] || pieceChar;
          sqEl.appendChild(span);
        }

        if (onSquareClick) {
          sqEl.addEventListener("click", () => onSquareClick(sqName, pieceChar));
        }
        container.appendChild(sqEl);
      }
    }
  }

  function setVisionStatus(status, message) {
    const pill = $("vision-status-pill");
    pill.className = "pill";
    const labels = {
      calibrated: "board clear · calibrated",
      idle: "board clear · ready",
      move_detected: "move detected",
      motion_detected: "motion detected",
      stabilizing: "stabilizing",
      occluded: "occluded",
      ambiguous: "ambiguous",
      error: "error",
    };
    if (status === "move_detected" || status === "calibrated" || status === "idle") {
      pill.classList.add("pill-ok");
    } else if (status === "motion_detected" || status === "stabilizing") {
      pill.classList.add("pill-motion");
    } else if (status === "occluded" || status === "error") {
      pill.classList.add("pill-warn");
    } else {
      pill.classList.add("pill-idle");
    }
    pill.textContent = labels[status] || status.replace(/_/g, " ");
    if (message) $("vision-message").textContent = message;
  }

  function updateEvalBar(cp) {
    // Clamp cp to [-800, 800] for visual bar height
    const clamped = Math.max(-800, Math.min(800, cp));
    const pct = 50 + (clamped / 800) * 46;
    $("eval-fill").style.height = `${pct.toFixed(1)}%`;
    if (Math.abs(cp) >= 15000) {
      $("eval-label").textContent = cp > 0 ? "+M" : "-M";
    } else {
      const pawns = (cp / 100).toFixed(1);
      $("eval-label").textContent = cp > 0 ? `+${pawns}` : pawns;
    }
  }

  function renderMoveLog(container, moves, selectedPly, onSelectMove) {
    container.innerHTML = "";
    if (!moves.length) {
      container.innerHTML = `<p class="muted-small">No moves recorded yet.</p>`;
      return;
    }
    for (let i = 0; i < moves.length; i += 2) {
      const w = moves[i];
      const b = moves[i + 1];
      const row = document.createElement("div");
      row.className = "move-row";

      const num = document.createElement("span");
      num.className = "move-num";
      num.textContent = `${w.move_number}.`;
      row.appendChild(num);

      row.appendChild(createMoveChip(w, selectedPly, onSelectMove));
      if (b) {
        row.appendChild(createMoveChip(b, selectedPly, onSelectMove));
      } else {
        row.appendChild(document.createElement("span"));
      }
      container.appendChild(row);
    }
    container.scrollTop = container.scrollHeight;
  }

  function createMoveChip(move, selectedPly, onSelectMove) {
    const chip = document.createElement("div");
    chip.className = `move-chip ${move.ply === selectedPly ? "active" : ""}`;
    chip.innerHTML = `<span>${move.san}</span><span class="badge badge-${move.classification}">${move.classification}</span>`;
    chip.addEventListener("click", () => onSelectMove(move));
    return chip;
  }

  function renderInsight(boxEl, move) {
    if (!move) {
      boxEl.innerHTML = `
        <div class="insight-header">
          <span class="insight-tag">Starting Position</span>
          <span class="muted-small">Waiting for 1. ...</span>
        </div>
        <p class="insight-text">Play or stream moves to get real-time evaluation, strategy tags, and best-move coaching.</p>`;
      return;
    }
    const better =
      move.best_move_san && move.best_move_san !== move.san
        ? `Best: <strong>${move.best_move_san}</strong>`
        : "Top Engine Choice";
    boxEl.innerHTML = `
      <div class="insight-header">
        <span class="insight-tag">${move.strategy_tag}</span>
        <span class="badge badge-${move.classification}">${move.classification} • ${better}</span>
      </div>
      <p class="insight-text">${move.insight}</p>`;
  }

  function renderLiveMatch() {
    const match = state.activeMatch;
    if (!match) return;

    $("live-match-title").textContent = `${match.title} (${match.white_player} vs ${match.black_player})`;
    $("live-opening-badge").textContent = match.opening_eco
      ? `${match.opening_eco} · ${match.opening_name}`
      : match.opening_name;

    $("live-white-acc").textContent = `${match.white_accuracy.toFixed(1)}%`;
    $("live-black-acc").textContent = `${match.black_accuracy.toFixed(1)}%`;

    const displayPly =
      state.selectedLivePly !== null && state.selectedLivePly <= match.moves.length
        ? state.selectedLivePly
        : match.moves.length;
    const activeMove = displayPly > 0 ? match.moves[displayPly - 1] : null;
    const fenToShow = activeMove ? activeMove.fen_after : match.current_fen;

    const { turn } = parseFenPlacement(match.current_fen);
    $("live-turn-indicator").textContent =
      match.status === "completed"
        ? `Finished (${match.result})`
        : `${turn === "w" ? "White" : "Black"} to move`;

    renderChessboard($("live-board"), fenToShow, {
      orientation: match.orientation,
      lastMoveUci: activeMove ? activeMove.uci : null,
      selectedSquare: state.selectedSquareLive,
      onSquareClick: handleLiveSquareClick,
    });

    const evalCp = activeMove ? activeMove.eval_after_cp : 0;
    updateEvalBar(evalCp);

    renderMoveLog($("live-move-list"), match.moves, displayPly, (m) => {
      state.selectedLivePly = m.ply;
      renderLiveMatch();
    });

    renderInsight($("live-insight-box"), activeMove);
  }

  async function handleLiveSquareClick(sqName, pieceChar) {
    const match = state.activeMatch;
    if (!match || match.status === "completed") return;
    if (state.selectedLivePly !== null && state.selectedLivePly < match.moves.length) {
      // Return to live board if user was inspecting an earlier ply
      state.selectedLivePly = null;
      state.selectedSquareLive = null;
      renderLiveMatch();
      return;
    }

    if (!state.selectedSquareLive) {
      if (!pieceChar) return;
      state.selectedSquareLive = sqName;
      renderLiveMatch();
      return;
    }

    if (state.selectedSquareLive === sqName) {
      state.selectedSquareLive = null;
      renderLiveMatch();
      return;
    }

    const uci = state.selectedSquareLive + sqName;
    state.selectedSquareLive = null;
    try {
      await submitManualMove(uci);
    } catch (err) {
      // Retry promotion to queen if pawn reached back rank
      if (uci.endsWith("8") || uci.endsWith("1")) {
        try {
          await submitManualMove(uci + "q");
          return;
        } catch (_) {}
      }
      setVisionStatus("error", err.message);
      renderLiveMatch();
    }
  }

  async function submitManualMove(moveStr) {
    if (!state.activeMatch) return;
    const updated = await api(`/api/matches/${state.activeMatch.id}/move`, {
      method: "POST",
      body: JSON.stringify({ move: moveStr }),
    });
    state.activeMatch = updated;
    state.selectedLivePly = null;
    renderLiveMatch();
  }

  function connectWebSocket(matchId) {
    if (state.ws) {
      state.ws.close();
      state.ws = null;
    }
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/matches/${matchId}`);
    ws.onmessage = (ev) => {
      const data = JSON.parse(ev.data);
      if (data.type === "vision_update") {
        state.wsFrameInFlight = false;
        const v = data.vision;
        setVisionStatus(v.status, v.message);
        if (v.warped_jpeg_b64) {
          $("warped-preview").src = `data:image/jpeg;base64,${v.warped_jpeg_b64}`;
          $("warped-preview").classList.remove("hidden");
        }
        if (data.match) {
          state.activeMatch = data.match;
          if (v.status === "move_detected") {
            state.selectedLivePly = null;
            pulseLiveBoard();
          }
          renderLiveMatch();
        }
      } else if (data.type === "calibrated") {
        state.corners = data.corners;
        drawCalibrationOverlay();
        setVisionStatus("calibrated", "4-corner calibration saved. Ready for moves.");
      } else if (data.type === "status") {
        setVisionStatus("idle", data.message);
      } else if (data.type === "error") {
        state.wsFrameInFlight = false;
        setVisionStatus("error", data.message);
      }
    };
    ws.onclose = () => {
      state.wsFrameInFlight = false;
    };
    state.ws = ws;
  }

  function pulseLiveBoard() {
    const board = $("live-board");
    if (!board) return;
    board.classList.add("board-sync-pulse");
    setTimeout(() => board.classList.remove("board-sync-pulse"), 650);
  }

  // Compute projective homography mapping unit square [0,1]^2 -> quad pts[0..3]
  function computeUnitSquareHomography(pts) {
    const [x0, y0] = pts[0];
    const [x1, y1] = pts[1];
    const [x2, y2] = pts[2];
    const [x3, y3] = pts[3];
    const dx1 = x1 - x2;
    const dx2 = x3 - x2;
    const dx3 = x0 - x1 + x2 - x3;
    const dy1 = y1 - y2;
    const dy2 = y3 - y2;
    const dy3 = y0 - y1 + y2 - y3;
    const det = dx1 * dy2 - dx2 * dy1;
    if (Math.abs(det) < 1e-8) return null;
    const g = (dx3 * dy2 - dx2 * dy3) / det;
    const h = (dx1 * dy3 - dx3 * dy1) / det;
    const a = x1 - x0 + g * x1;
    const b = x3 - x0 + h * x3;
    const c = x0;
    const d = y1 - y0 + g * y1;
    const e = y3 - y0 + h * y3;
    const f = y0;
    return (u, v) => {
      const denom = g * u + h * v + 1;
      return [(a * u + b * v + c) / denom, (d * u + e * v + f) / denom];
    };
  }

  function drawCalibrationOverlay() {
    const canvas = $("calibration-overlay");
    const rect = $("camera-stage").getBoundingClientRect();
    canvas.width = rect.width || 640;
    canvas.height = rect.height || 480;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const pts = state.calibrating ? state.pendingCorners : state.corners;
    if (!pts.length) return;

    if (pts.length === 4) {
      const project = computeUnitSquareHomography(pts);
      if (project) {
        ctx.strokeStyle = state.calibrating
          ? "rgba(56, 189, 248, 0.45)"
          : "rgba(34, 197, 94, 0.35)";
        ctx.lineWidth = 1;
        for (let i = 1; i < 8; i++) {
          const t = i / 8;
          const [ax, ay] = project(t, 0);
          const [bx, by] = project(t, 1);
          ctx.beginPath();
          ctx.moveTo(ax * canvas.width, ay * canvas.height);
          ctx.lineTo(bx * canvas.width, by * canvas.height);
          ctx.stroke();

          const [cx, cy] = project(0, t);
          const [dx, dy] = project(1, t);
          ctx.beginPath();
          ctx.moveTo(cx * canvas.width, cy * canvas.height);
          ctx.lineTo(dx * canvas.width, dy * canvas.height);
          ctx.stroke();
        }
      }
    }

    ctx.strokeStyle = state.calibrating ? "#38bdf8" : "rgba(34, 197, 94, 0.9)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    pts.forEach((p, idx) => {
      const x = p[0] * canvas.width;
      const y = p[1] * canvas.height;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    if (pts.length === 4) ctx.closePath();
    ctx.stroke();

    pts.forEach((p, idx) => {
      const x = p[0] * canvas.width;
      const y = p[1] * canvas.height;
      ctx.fillStyle = state.calibrating ? "#38bdf8" : "#22c55e";
      ctx.beginPath();
      ctx.arc(x, y, 8, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#06210f";
      ctx.font = "bold 11px sans-serif";
      ctx.fillText(String(idx + 1), x - 3.5, y + 4);
    });

    if (pts.length === 4 && !state.calibrating) {
      const orient = state.activeMatch ? state.activeMatch.orientation : "white";
      const topLabel = orient === "white" ? "TOP (Black side)" : "TOP (White side)";
      const botLabel = orient === "white" ? "BOTTOM (White side)" : "BOTTOM (Black side)";
      const topX = ((pts[0][0] + pts[1][0]) / 2) * canvas.width;
      const topY = ((pts[0][1] + pts[1][1]) / 2) * canvas.height;
      const botX = ((pts[2][0] + pts[3][0]) / 2) * canvas.width;
      const botY = ((pts[2][1] + pts[3][1]) / 2) * canvas.height;
      ctx.font = "bold 11px sans-serif";
      ctx.textAlign = "center";
      ctx.fillStyle = "rgba(0,0,0,0.65)";
      ctx.fillRect(topX - 58, Math.max(2, topY - 18), 116, 15);
      ctx.fillRect(botX - 64, Math.min(canvas.height - 17, botY + 5), 128, 15);
      ctx.fillStyle = "#86efac";
      ctx.fillText(topLabel, topX, Math.max(13, topY - 7));
      ctx.fillText(botLabel, botX, Math.min(canvas.height - 6, botY + 16));
      ctx.textAlign = "left";
    }
  }

  async function saveCalibration() {
    if (!state.activeMatch) return;
    await api(`/api/matches/${state.activeMatch.id}/calibrate`, {
      method: "POST",
      body: JSON.stringify({
        corners: state.corners,
        orientation: state.activeMatch.orientation,
        sensitivity: state.sensitivity,
      }),
    });
    setVisionStatus("calibrated", "Board aligned & baseline locked. Ready for live moves.");
    drawCalibrationOverlay();
  }

  function checkSecureContextNotice() {
    const warn = $("camera-insecure-warning");
    if (!warn) return;
    if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      warn.classList.remove("hidden");
      const text = $("camera-insecure-text");
      const link = $("btn-open-localhost");
      if (location.hostname === "0.0.0.0") {
        text.innerHTML =
          "Browser blocks camera on <code>0.0.0.0</code>. Open on <code>localhost</code> or use <strong>Mac/USB/IP Cam</strong> below.";
        link.href = `${location.protocol}//localhost:${location.port || 8000}${location.pathname}`;
        link.classList.remove("hidden");
      } else {
        text.innerHTML =
          "Browser camera requires <code>localhost</code> or HTTPS. You can still use <strong>Use Mac/USB/IP Cam</strong> below.";
        link.classList.add("hidden");
      }
    } else {
      warn.classList.add("hidden");
    }
  }

  async function refreshCameraDevices() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const cams = devices.filter((d) => d.kind === "videoinput");
      const sel = $("camera-select");
      if (!cams.length) {
        sel.classList.add("hidden");
        return;
      }
      sel.innerHTML = "";
      cams.forEach((cam, idx) => {
        const opt = document.createElement("option");
        opt.value = cam.deviceId;
        opt.textContent = cam.label || `Camera ${idx + 1}`;
        sel.appendChild(opt);
      });
      if (state.selectedDeviceId && cams.some((c) => c.deviceId === state.selectedDeviceId)) {
        sel.value = state.selectedDeviceId;
      }
      sel.classList.remove("hidden");
    } catch (_) {}
  }

  async function acquireCameraStream() {
    const attempts = [];
    if (state.selectedDeviceId) {
      attempts.push({
        video: { deviceId: { exact: state.selectedDeviceId }, width: { ideal: 960 }, height: { ideal: 720 } },
        audio: false,
      });
      attempts.push({ video: { deviceId: { exact: state.selectedDeviceId } }, audio: false });
    }
    attempts.push({
      video: { facingMode: state.facingMode, width: { ideal: 960 }, height: { ideal: 720 } },
      audio: false,
    });
    attempts.push({ video: { facingMode: state.facingMode }, audio: false });
    attempts.push({ video: true, audio: false });

    let lastErr = null;
    for (const constraints of attempts) {
      try {
        return await navigator.mediaDevices.getUserMedia(constraints);
      } catch (err) {
        lastErr = err;
        // Permission denied won't succeed with relaxed constraints
        if (err && err.name === "NotAllowedError") throw err;
      }
    }
    throw lastErr || new Error("No camera stream available.");
  }

  function syncCameraStageAspect(w, h) {
    if (!w || !h) return;
    $("camera-stage").style.aspectRatio = `${w} / ${h}`;
    drawCalibrationOverlay();
  }

  async function startCamera() {
    checkSecureContextNotice();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setVisionStatus(
        "error",
        location.hostname === "0.0.0.0"
          ? "Browser blocks camera on 0.0.0.0 — switch to http://localhost:8000 or click 'Use Mac/USB/IP Cam'."
          : "Browser camera requires localhost or HTTPS — or click 'Use Mac/USB/IP Cam'."
      );
      return;
    }
    await stopLocalCamera();
    stopCamera();
    try {
      const stream = await acquireCameraStream();
      state.mediaStream = stream;
      const video = $("camera-video");
      video.onloadedmetadata = () => syncCameraStageAspect(video.videoWidth, video.videoHeight);
      video.onresize = () => syncCameraStageAspect(video.videoWidth, video.videoHeight);
      video.srcObject = stream;
      await video.play();
      syncCameraStageAspect(video.videoWidth, video.videoHeight);
      $("sim-camera-img").classList.add("hidden");
      $("camera-placeholder").classList.add("hidden");
      $("btn-start-cam").classList.add("hidden");
      $("btn-stop-cam").classList.remove("hidden");

      if (state.activeMatch && (!state.ws || state.ws.readyState > 1)) {
        connectWebSocket(state.activeMatch.id);
      }
      await refreshCameraDevices();

      setVisionStatus("idle", "Live camera streaming to AI vision tracker...");
      drawCalibrationOverlay();

      const captureCanvas = document.createElement("canvas");
      state.wsFrameInFlight = false;
      state.frameTimer = setInterval(() => {
        if (!state.ws || state.ws.readyState !== WebSocket.OPEN) return;
        if (state.wsFrameInFlight) return;
        if (video.readyState < 2 || !video.videoWidth) return;
        captureCanvas.width = video.videoWidth;
        captureCanvas.height = video.videoHeight;
        const ctx = captureCanvas.getContext("2d");
        ctx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
        const dataUrl = captureCanvas.toDataURL("image/jpeg", 0.72);
        state.wsFrameInFlight = true;
        state.ws.send(JSON.stringify({ type: "frame", image: dataUrl, include_preview: true }));
      }, 250);
    } catch (err) {
      let msg = err.message || String(err);
      if (err.name === "NotAllowedError") {
        msg = "Camera permission denied. Allow camera access in your browser & macOS Privacy settings, or try 'Use Mac/USB/IP Cam'.";
      } else if (err.name === "NotFoundError") {
        msg = "No browser camera found. Connect a webcam or use 'Use Mac/USB/IP Cam'.";
      } else if (err.name === "NotReadableError") {
        msg = "Camera is busy in another app (Zoom/FaceTime/Photo Booth). Close it or pick another device.";
      }
      setVisionStatus("error", msg);
    }
  }

  function stopCamera() {
    if (state.frameTimer) {
      clearInterval(state.frameTimer);
      state.frameTimer = null;
    }
    if (state.mediaStream) {
      state.mediaStream.getTracks().forEach((t) => t.stop());
      state.mediaStream = null;
    }
    $("camera-video").srcObject = null;
    $("btn-start-cam").classList.remove("hidden");
    $("btn-stop-cam").classList.add("hidden");
  }

  async function startLocalCamera() {
    if (!state.activeMatch) return;
    stopCamera();
    await stopLocalCamera();
    const source = ($("local-cam-source").value || "0").trim();
    try {
      await api(`/api/matches/${state.activeMatch.id}/local-camera/start`, {
        method: "POST",
        body: JSON.stringify({ source }),
      });
      $("btn-start-local-cam").classList.add("hidden");
      $("btn-stop-local-cam").classList.remove("hidden");
      $("camera-placeholder").classList.add("hidden");
      setVisionStatus("idle", `Streaming from OpenCV camera (${source})...`);

      state.localCamTimer = setInterval(async () => {
        if (state.localCamBusy || !state.activeMatch) return;
        state.localCamBusy = true;
        try {
          const res = await api(`/api/matches/${state.activeMatch.id}/local-camera/tick`, {
            method: "POST",
          });
          if (res.camera_jpeg_b64) {
            $("sim-camera-img").src = `data:image/jpeg;base64,${res.camera_jpeg_b64}`;
            $("sim-camera-img").classList.remove("hidden");
          }
          if (res.vision) {
            setVisionStatus(res.vision.status, res.vision.message);
            if (res.vision.warped_jpeg_b64) {
              $("warped-preview").src = `data:image/jpeg;base64,${res.vision.warped_jpeg_b64}`;
              $("warped-preview").classList.remove("hidden");
            }
          }
          if (res.match) {
            state.activeMatch = res.match;
            if (res.vision && res.vision.status === "move_detected") {
              state.selectedLivePly = null;
              pulseLiveBoard();
            }
            renderLiveMatch();
          }
          drawCalibrationOverlay();
        } catch (err) {
          setVisionStatus("error", err.message);
          await stopLocalCamera();
        } finally {
          state.localCamBusy = false;
        }
      }, 260);
    } catch (err) {
      setVisionStatus("error", err.message);
    }
  }

  async function stopLocalCamera() {
    if (state.localCamTimer) {
      clearInterval(state.localCamTimer);
      state.localCamTimer = null;
    }
    state.localCamBusy = false;
    $("btn-start-local-cam").classList.remove("hidden");
    $("btn-stop-local-cam").classList.add("hidden");
    if (state.activeMatch) {
      try {
        await api(`/api/matches/${state.activeMatch.id}/local-camera/stop`, { method: "POST" });
      } catch (_) {}
    }
  }

  async function runDemoStep(simulateHand = false) {
    if (!state.activeMatch) return;
    stopCamera();
    await stopLocalCamera();
    const res = await api(`/api/matches/${state.activeMatch.id}/demo-step`, {
      method: "POST",
      body: JSON.stringify({ simulate_hand: simulateHand }),
    });
    if (res.camera_jpeg_b64) {
      $("sim-camera-img").src = `data:image/jpeg;base64,${res.camera_jpeg_b64}`;
      $("sim-camera-img").classList.remove("hidden");
      $("camera-placeholder").classList.add("hidden");
    }
    if (res.vision) {
      setVisionStatus(res.vision.status, res.vision.message);
      if (res.vision.warped_jpeg_b64) {
        $("warped-preview").src = `data:image/jpeg;base64,${res.vision.warped_jpeg_b64}`;
        $("warped-preview").classList.remove("hidden");
      }
    }
    if (res.match) {
      state.activeMatch = res.match;
      state.selectedLivePly = null;
      if (res.vision && res.vision.status === "move_detected") {
        pulseLiveBoard();
      }
      renderLiveMatch();
    }
    drawCalibrationOverlay();
    return res;
  }

  function toggleAutoDemo() {
    if (state.autoDemoTimer) {
      clearInterval(state.autoDemoTimer);
      state.autoDemoTimer = null;
      $("btn-demo-auto").textContent = "Auto-Play Demo";
      return;
    }
    $("btn-demo-auto").textContent = "Stop Auto-Demo";
    runDemoStep(false);
    state.autoDemoTimer = setInterval(async () => {
      if (!state.activeMatch || state.activeMatch.status === "completed") {
        toggleAutoDemo();
        return;
      }
      const res = await runDemoStep(false);
      if (res && res.vision && res.vision.status === "idle") {
        toggleAutoDemo();
      }
    }, 1300);
  }

  // ---- Review Tab ----
  async function loadMatchHistory() {
    const matches = await api("/api/matches");
    const listEl = $("match-history-list");
    listEl.innerHTML = "";
    if (!matches.length) {
      listEl.innerHTML = `<p class="muted-small">No matches recorded yet.</p>`;
      return;
    }
    matches.forEach((m) => {
      const item = document.createElement("div");
      item.className = `history-item ${state.reviewMatch && state.reviewMatch.id === m.id ? "active" : ""}`;
      item.innerHTML = `
        <strong>${m.title}</strong>
        <div class="muted-small">${m.white_player} vs ${m.black_player} • ${m.move_count} moves</div>
        <div class="muted-small">${m.opening_name} • ${m.status === "completed" ? m.result : "Live"}</div>`;
      item.addEventListener("click", () => selectReviewMatch(m.id));
      listEl.appendChild(item);
    });

    if (!state.reviewMatch && matches.length) {
      await selectReviewMatch(matches[0].id);
    }
  }

  async function selectReviewMatch(matchId) {
    state.reviewMatch = await api(`/api/matches/${matchId}`);
    state.reviewPly = state.reviewMatch.moves.length;
    renderReview();
    loadMatchHistoryHighlights();
  }

  function loadMatchHistoryHighlights() {
    document.querySelectorAll(".history-item").forEach((el, idx) => {
      // Refresh list cleanly on next load
    });
  }

  function renderEvalChart(moves) {
    const svg = $("eval-chart");
    svg.innerHTML = "";
    const w = 400;
    const h = 110;
    const mid = h / 2;

    const zeroLine = document.createElementNS("http://www.w3.org/2000/svg", "line");
    zeroLine.setAttribute("x1", "0");
    zeroLine.setAttribute("x2", String(w));
    zeroLine.setAttribute("y1", String(mid));
    zeroLine.setAttribute("y2", String(mid));
    zeroLine.setAttribute("stroke", "#334155");
    zeroLine.setAttribute("stroke-dasharray", "4 4");
    svg.appendChild(zeroLine);

    if (!moves.length) return;
    const pts = moves.map((m, idx) => {
      const x = moves.length === 1 ? w / 2 : (idx / (moves.length - 1)) * w;
      const cp = Math.max(-700, Math.min(700, m.eval_after_cp));
      const y = mid - (cp / 700) * (mid - 8);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });

    const poly = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
    poly.setAttribute("fill", "none");
    poly.setAttribute("stroke", "#38bdf8");
    poly.setAttribute("stroke-width", "2.5");
    poly.setAttribute("points", pts.join(" "));
    svg.appendChild(poly);

    moves.forEach((m, idx) => {
      const x = moves.length === 1 ? w / 2 : (idx / (moves.length - 1)) * w;
      const cp = Math.max(-700, Math.min(700, m.eval_after_cp));
      const y = mid - (cp / 700) * (mid - 8);
      const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      dot.setAttribute("cx", x.toFixed(1));
      dot.setAttribute("cy", y.toFixed(1));
      dot.setAttribute("r", m.ply === state.reviewPly ? "5" : "3");
      dot.setAttribute(
        "fill",
        m.classification === "Blunder"
          ? "#ef4444"
          : m.classification === "Mistake"
          ? "#f97316"
          : "#22c55e"
      );
      dot.style.cursor = "pointer";
      dot.addEventListener("click", () => {
        state.reviewPly = m.ply;
        renderReview();
      });
      svg.appendChild(dot);
    });
  }

  function renderReview() {
    const m = state.reviewMatch;
    if (!m) return;
    $("review-title").textContent = `${m.title} (${m.white_player} vs ${m.black_player})`;
    $("review-opening").textContent = m.opening_eco ? `${m.opening_eco} · ${m.opening_name}` : m.opening_name;
    $("rev-white-acc").textContent = `${m.white_accuracy.toFixed(1)}%`;
    $("rev-black-acc").textContent = `${m.black_accuracy.toFixed(1)}%`;

    const ply = Math.max(0, Math.min(m.moves.length, state.reviewPly));
    state.reviewPly = ply;
    const move = ply > 0 ? m.moves[ply - 1] : null;
    const fen = move ? move.fen_after : "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    $("rev-ply-label").textContent = `Move ${ply} / ${m.moves.length}`;
    renderChessboard($("review-board"), fen, {
      orientation: m.orientation,
      lastMoveUci: move ? move.uci : null,
    });
    renderEvalChart(m.moves);
    renderInsight($("review-insight-box"), move);
    renderMoveLog($("review-move-list"), m.moves, ply, (mv) => {
      state.reviewPly = mv.ply;
      renderReview();
    });
  }

  // ---- Stats & Puzzles Tab ----
  async function loadStatsAndPuzzles(theme = "All") {
    const [stats, puzData] = await Promise.all([
      api("/api/stats"),
      api(`/api/puzzles${theme && theme !== "All" ? `?theme=${encodeURIComponent(theme)}` : ""}`),
    ]);

    $("stats-kpis").innerHTML = `
      <div class="kpi-card"><span class="muted-small">Matches Recorded</span><strong>${stats.total_matches}</strong></div>
      <div class="kpi-card"><span class="muted-small">Total Moves Analyzed</span><strong>${stats.total_moves}</strong></div>
      <div class="kpi-card"><span class="muted-small">Average Accuracy</span><strong>${stats.average_accuracy.toFixed(1)}%</strong></div>
      <div class="kpi-card"><span class="muted-small">Puzzles Solved</span><strong>${stats.puzzles_solved} / ${stats.puzzles_attempted}</strong></div>
    `;

    const phaseEl = $("phase-bars");
    phaseEl.innerHTML = "";
    Object.entries(stats.phase_accuracy).forEach(([phase, val]) => {
      const row = document.createElement("div");
      row.className = "phase-row";
      row.innerHTML = `
        <div class="phase-label"><span>${phase}</span><strong>${val.toFixed(1)}%</strong></div>
        <div class="bar-track"><div class="bar-fill" style="width:${val}%"></div></div>`;
      phaseEl.appendChild(row);
    });

    const weakEl = $("weakness-list");
    weakEl.innerHTML = "";
    if (!stats.weakness_themes.length) {
      weakEl.innerHTML = `<p class="muted-small">No mistakes logged yet — play or simulate a match to detect your weak areas!</p>`;
    } else {
      stats.weakness_themes.forEach((w) => {
        const div = document.createElement("div");
        div.className = "weakness-item";
        div.innerHTML = `
          <div><strong>${w.theme}</strong><div class="muted-small">${w.errors} errors (${w.blunders} blunders)</div></div>
          <button class="btn btn-xs btn-accent">Train</button>`;
        div.querySelector("button").addEventListener("click", () => {
          $("puzzle-theme-filter").value = w.theme;
          loadStatsAndPuzzles(w.theme);
        });
        weakEl.appendChild(div);
      });
    }

    const classEl = $("class-breakdown");
    classEl.innerHTML = "";
    Object.entries(stats.classification_counts).forEach(([cls, cnt]) => {
      const span = document.createElement("span");
      span.className = `badge badge-${cls}`;
      span.textContent = `${cls}: ${cnt}`;
      classEl.appendChild(span);
    });

    const filterSel = $("puzzle-theme-filter");
    const prevVal = theme || "All";
    filterSel.innerHTML = "";
    puzData.themes.forEach((t) => {
      const opt = document.createElement("option");
      opt.value = t;
      opt.textContent = t;
      filterSel.appendChild(opt);
    });
    if (puzData.themes.includes(prevVal)) filterSel.value = prevVal;

    $("puzzle-focus-note").textContent = puzData.recommended_focus.length
      ? `Targeted focus from your matches: ${puzData.recommended_focus.join(", ")}`
      : "Prioritized across key tactical & strategic themes";

    state.puzzles = puzData.puzzles;
    state.puzzleIndex = 0;
    renderCurrentPuzzle();
  }

  function renderCurrentPuzzle() {
    const p = state.puzzles[state.puzzleIndex];
    if (!p) return;
    state.puzzleSelectedSq = null;
    state.puzzleSolvedCurrent = false;
    $("puzzle-theme-badge").textContent = p.theme;
    $("puzzle-diff-badge").textContent = p.difficulty;
    $("puzzle-title").textContent = p.title;
    $("puzzle-desc").textContent = p.description;
    $("puzzle-feedback").classList.add("hidden");
    renderPuzzleBoard();
  }

  function renderPuzzleBoard() {
    const p = state.puzzles[state.puzzleIndex];
    if (!p) return;
    const { turn } = parseFenPlacement(p.fen);
    renderChessboard($("puzzle-board"), p.fen, {
      orientation: turn === "w" ? "white" : "black",
      selectedSquare: state.puzzleSelectedSq,
      onSquareClick: handlePuzzleSquareClick,
    });
  }

  async function handlePuzzleSquareClick(sqName, pieceChar) {
    const p = state.puzzles[state.puzzleIndex];
    if (!p || state.puzzleSolvedCurrent) return;

    if (!state.puzzleSelectedSq) {
      if (!pieceChar) return;
      state.puzzleSelectedSq = sqName;
      renderPuzzleBoard();
      return;
    }

    if (state.puzzleSelectedSq === sqName) {
      state.puzzleSelectedSq = null;
      renderPuzzleBoard();
      return;
    }

    const attemptUci = state.puzzleSelectedSq + sqName;
    state.puzzleSelectedSq = null;
    const expected = p.solution_uci[0];
    const solved = attemptUci === expected || attemptUci + "q" === expected;

    const fb = $("puzzle-feedback");
    fb.classList.remove("hidden");
    if (solved) {
      state.puzzleSolvedCurrent = true;
      fb.innerHTML = `<div class="insight-header"><span class="insight-tag">Solved! (${p.solution_san[0]})</span></div><p class="insight-text">${p.explanation}</p>`;
    } else {
      fb.innerHTML = `<div class="insight-header"><span class="insight-tag" style="color:#fca5a5">Not quite (${attemptUci})</span></div><p class="insight-text">Try again! Hint: ${p.hint}</p>`;
    }
    renderPuzzleBoard();

    await api("/api/puzzles/attempt", {
      method: "POST",
      body: JSON.stringify({ puzzle_id: p.id, solved }),
    });
  }

  // ---- Init & Event Wiring ----
  async function ensureInitialMatch() {
    const health = await api("/api/health");
    $("engine-badge").textContent = `Engine: ${health.engine}`;

    const matches = await api("/api/matches");
    const live = matches.find((m) => m.status === "live") || matches[0];
    if (live) {
      state.activeMatch = await api(`/api/matches/${live.id}`);
    } else {
      state.activeMatch = await api("/api/matches", {
        method: "POST",
        body: JSON.stringify({
          title: "Home Board Match",
          white_player: "You (White)",
          black_player: "Opponent (Black)",
          orientation: "white",
        }),
      });
    }
    renderLiveMatch();
    connectWebSocket(state.activeMatch.id);
    drawCalibrationOverlay();
    checkSecureContextNotice();
    refreshCameraDevices();
  }

  function wireEvents() {
    // Tabs
    document.querySelectorAll(".tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        const target = btn.dataset.tab;
        $(`tab-${target}`).classList.add("active");
        if (target === "review") loadMatchHistory();
        if (target === "puzzles") loadStatsAndPuzzles($("puzzle-theme-filter").value || "All");
      });
    });

    // Camera & Calibration
    $("btn-start-cam").addEventListener("click", startCamera);
    $("btn-stop-cam").addEventListener("click", stopCamera);
    $("camera-select").addEventListener("change", (ev) => {
      state.selectedDeviceId = ev.target.value;
      if (state.mediaStream) startCamera();
    });
    $("btn-start-local-cam").addEventListener("click", startLocalCamera);
    $("btn-stop-local-cam").addEventListener("click", stopLocalCamera);
    $("btn-switch-cam").addEventListener("click", () => {
      state.selectedDeviceId = "";
      state.facingMode = state.facingMode === "environment" ? "user" : "environment";
      if (state.mediaStream) startCamera();
    });

    $("btn-calibrate").addEventListener("click", () => {
      state.calibrating = true;
      state.pendingCorners = [];
      $("calibration-help").classList.remove("hidden");
      drawCalibrationOverlay();
    });

    $("btn-cancel-cal").addEventListener("click", () => {
      state.calibrating = false;
      state.pendingCorners = [];
      $("calibration-help").classList.add("hidden");
      drawCalibrationOverlay();
    });

    const overlay = $("calibration-overlay");
    overlay.addEventListener("pointerdown", (ev) => {
      if (state.calibrating) return;
      const rect = overlay.getBoundingClientRect();
      const nx = (ev.clientX - rect.left) / rect.width;
      const ny = (ev.clientY - rect.top) / rect.height;
      let hit = -1;
      let minDist = 0.05;
      state.corners.forEach((c, idx) => {
        const d = Math.hypot(c[0] - nx, c[1] - ny);
        if (d < minDist) {
          minDist = d;
          hit = idx;
        }
      });
      if (hit >= 0) {
        state.draggingCornerIdx = hit;
        overlay.setPointerCapture(ev.pointerId);
      }
    });

    overlay.addEventListener("pointermove", (ev) => {
      if (state.draggingCornerIdx < 0) return;
      const rect = overlay.getBoundingClientRect();
      const nx = Math.max(0.01, Math.min(0.99, (ev.clientX - rect.left) / rect.width));
      const ny = Math.max(0.01, Math.min(0.99, (ev.clientY - rect.top) / rect.height));
      state.corners[state.draggingCornerIdx] = [Number(nx.toFixed(4)), Number(ny.toFixed(4))];
      drawCalibrationOverlay();
    });

    overlay.addEventListener("pointerup", async () => {
      if (state.draggingCornerIdx < 0) return;
      state.draggingCornerIdx = -1;
      await saveCalibration();
    });

    overlay.addEventListener("click", async (ev) => {
      if (!state.calibrating || !state.activeMatch) return;
      const rect = ev.target.getBoundingClientRect();
      const x = Number(((ev.clientX - rect.left) / rect.width).toFixed(4));
      const y = Number(((ev.clientY - rect.top) / rect.height).toFixed(4));
      state.pendingCorners.push([x, y]);
      drawCalibrationOverlay();

      if (state.pendingCorners.length === 4) {
        state.corners = state.pendingCorners.map((c) => [...c]);
        state.calibrating = false;
        $("calibration-help").classList.add("hidden");
        await saveCalibration();
      }
    });

    $("vision-sensitivity").addEventListener("input", (ev) => {
      state.sensitivity = Number(ev.target.value);
      $("vision-sensitivity-val").textContent = `${state.sensitivity.toFixed(1)}x`;
    });
    $("vision-sensitivity").addEventListener("change", async () => {
      await saveCalibration();
    });

    $("sim-camera-img").addEventListener("load", () => {
      const img = $("sim-camera-img");
      syncCameraStageAspect(img.naturalWidth, img.naturalHeight);
    });

    $("btn-rotate-grid").addEventListener("click", async () => {
      if (!state.activeMatch || state.corners.length !== 4) return;
      state.corners = [state.corners[3], state.corners[0], state.corners[1], state.corners[2]];
      await saveCalibration();
    });

    $("btn-reset-ref").addEventListener("click", async () => {
      if (!state.activeMatch) return;
      await api(`/api/matches/${state.activeMatch.id}/reset-reference`, { method: "POST" });
      setVisionStatus("idle", "Baseline reset — next clear frame locks current board.");
    });

    // Demo simulator
    $("btn-demo-step").addEventListener("click", () => runDemoStep(false));
    $("btn-demo-hand").addEventListener("click", () => runDemoStep(true));
    $("btn-demo-auto").addEventListener("click", toggleAutoDemo);

    // Live match actions
    $("btn-flip-board").addEventListener("click", async () => {
      if (!state.activeMatch) return;
      const nextOrientation = state.activeMatch.orientation === "white" ? "black" : "white";
      await api(`/api/matches/${state.activeMatch.id}/calibrate`, {
        method: "POST",
        body: JSON.stringify({ corners: state.corners, orientation: nextOrientation }),
      });
      state.activeMatch.orientation = nextOrientation;
      renderLiveMatch();
    });

    $("btn-undo-move").addEventListener("click", async () => {
      if (!state.activeMatch) return;
      state.activeMatch = await api(`/api/matches/${state.activeMatch.id}/undo`, { method: "POST" });
      state.selectedLivePly = null;
      renderLiveMatch();
    });

    $("btn-finish-match").addEventListener("click", async () => {
      if (!state.activeMatch) return;
      state.activeMatch = await api(`/api/matches/${state.activeMatch.id}/finish`, {
        method: "POST",
        body: JSON.stringify({ result: "*" }),
      });
      renderLiveMatch();
    });

    $("manual-move-form").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const input = $("manual-move-input");
      const val = input.value.trim();
      if (!val) return;
      try {
        await submitManualMove(val);
        input.value = "";
      } catch (err) {
        setVisionStatus("error", err.message);
      }
    });

    $("btn-copy-pgn").addEventListener("click", async () => {
      if (!state.activeMatch) return;
      await navigator.clipboard.writeText(state.activeMatch.pgn || "");
      setVisionStatus("calibrated", "PGN copied to clipboard.");
    });

    // New match modal
    $("btn-new-match").addEventListener("click", () => $("new-match-modal").classList.remove("hidden"));
    $("btn-close-modal").addEventListener("click", () => $("new-match-modal").classList.add("hidden"));
    $("new-match-form").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const fd = new FormData(ev.target);
      const created = await api("/api/matches", {
        method: "POST",
        body: JSON.stringify({
          title: fd.get("title"),
          white_player: fd.get("white_player"),
          black_player: fd.get("black_player"),
          orientation: fd.get("orientation"),
        }),
      });
      state.activeMatch = created;
      state.selectedLivePly = null;
      $("new-match-modal").classList.add("hidden");
      renderLiveMatch();
      connectWebSocket(created.id);
    });

    // Review controls
    $("btn-refresh-matches").addEventListener("click", loadMatchHistory);
    $("rev-first").addEventListener("click", () => { state.reviewPly = 0; renderReview(); });
    $("rev-prev").addEventListener("click", () => { state.reviewPly--; renderReview(); });
    $("rev-next").addEventListener("click", () => { state.reviewPly++; renderReview(); });
    $("rev-last").addEventListener("click", () => {
      if (state.reviewMatch) state.reviewPly = state.reviewMatch.moves.length;
      renderReview();
    });
    $("btn-review-pgn").addEventListener("click", () => {
      if (!state.reviewMatch) return;
      const blob = new Blob([state.reviewMatch.pgn || ""], { type: "text/plain" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `${state.reviewMatch.title.replace(/\s+/g, "_")}.pgn`;
      a.click();
    });

    // Puzzles controls
    $("puzzle-theme-filter").addEventListener("change", (ev) => loadStatsAndPuzzles(ev.target.value));
    $("btn-puzzle-hint").addEventListener("click", () => {
      const p = state.puzzles[state.puzzleIndex];
      if (!p) return;
      const fb = $("puzzle-feedback");
      fb.classList.remove("hidden");
      fb.innerHTML = `<div class="insight-header"><span class="insight-tag">Hint</span></div><p class="insight-text">${p.hint}</p>`;
    });
    $("btn-puzzle-solution").addEventListener("click", () => {
      const p = state.puzzles[state.puzzleIndex];
      if (!p) return;
      const fb = $("puzzle-feedback");
      fb.classList.remove("hidden");
      fb.innerHTML = `<div class="insight-header"><span class="insight-tag">Solution: ${p.solution_san[0]}</span></div><p class="insight-text">${p.explanation}</p>`;
    });
    $("btn-puzzle-next").addEventListener("click", () => {
      if (!state.puzzles.length) return;
      state.puzzleIndex = (state.puzzleIndex + 1) % state.puzzles.length;
      renderCurrentPuzzle();
    });

    window.addEventListener("resize", drawCalibrationOverlay);
  }

  wireEvents();
  ensureInitialMatch().catch((err) => {
    setVisionStatus("error", err.message);
  });
})();
