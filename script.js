/* =========================================================================
   AI Sports Biomechanics & Training Coach
   Vanilla JS (ES module). No build step, no backend.

   Sections
   1. Configuration            6. Rendering (skeleton, HUD, score)
   2. DOM and state            7. Video sources (files and camera)
   3. Maths                    8. Playback, sync and frame stepping
   4. Model loading            9. Coaching report
   5. Detection loop          10. Events and start-up
   ========================================================================= */

/* ───────────────────────── 1. Configuration ───────────────────────── */

// Pinned on purpose: "@latest" can break a working site without warning.
const MP_VERSION = '0.10.35';
const MP_BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}`;

// For higher accuracy (slower), replace both "lite" words with "full".
const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';

const FRAME_STEP = 1 / 30;      // seconds
const GOOD_DEG = 15;            // green up to here
const WARN_DEG = 25;            // yellow up to here, red above
const ZERO_SCORE_DEG = 90;      // a joint this far off scores 0 %
const MIN_VISIBILITY = 0.5;     // ignore joints the model cannot really see
const MIN_JOINTS_FOR_SCORE = 4;
const SAMPLE_INTERVAL = 0.1;    // seconds of reference video between samples
const MIN_SAMPLES = 10;         // per joint, before it appears in the report

const COLORS = {
  pro: '#00d4ff',
  good: '#00ff88',
  warn: '#ffcc00',
  bad: '#ff3366',
  neutral: '#8d9bbd',
};

// MediaPipe landmark indices: [first, vertex, last]
const JOINTS = [
  { key: 'lElbow',    name: 'Left Elbow',     pts: [11, 13, 15], mirror: 'rElbow' },
  { key: 'rElbow',    name: 'Right Elbow',    pts: [12, 14, 16], mirror: 'lElbow' },
  { key: 'lShoulder', name: 'Left Shoulder',  pts: [23, 11, 13], mirror: 'rShoulder' },
  { key: 'rShoulder', name: 'Right Shoulder', pts: [24, 12, 14], mirror: 'lShoulder' },
  { key: 'lHip',      name: 'Left Hip',       pts: [11, 23, 25], mirror: 'rHip' },
  { key: 'rHip',      name: 'Right Hip',      pts: [12, 24, 26], mirror: 'lHip' },
  { key: 'lKnee',     name: 'Left Knee',      pts: [23, 25, 27], mirror: 'rKnee' },
  { key: 'rKnee',     name: 'Right Knee',     pts: [24, 26, 28], mirror: 'lKnee' },
];

// Which joints decide a bone's colour (the worst one wins).
const BONE_JOINTS = {
  '11-13': ['lShoulder', 'lElbow'], '13-15': ['lElbow'],
  '12-14': ['rShoulder', 'rElbow'], '14-16': ['rElbow'],
  '11-23': ['lShoulder', 'lHip'],   '12-24': ['rShoulder', 'rHip'],
  '23-25': ['lHip', 'lKnee'],       '25-27': ['lKnee'],
  '24-26': ['rHip', 'rKnee'],       '26-28': ['rKnee'],
};

// Body only; the detailed face points are left out to keep the view clean.
const BONES = [
  [11, 12], [23, 24], [11, 13], [13, 15], [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 25], [25, 27], [24, 26], [26, 28],
  [15, 17], [15, 19], [15, 21], [17, 19], [16, 18], [16, 20], [16, 22], [18, 20],
  [27, 29], [27, 31], [29, 31], [28, 30], [28, 32], [30, 32],
];

/* ───────────────────────── 2. DOM and state ───────────────────────── */

const $ = (id) => document.getElementById(id);

const ui = {
  status: $('modelStatus'), statusText: $('modelStatusText'), retry: $('retryBtn'),
  refFile: $('refFile'), traineeFile: $('traineeFile'), traineeFileLabel: $('traineeFileLabel'),
  modeFile: $('modeFile'), modeCam: $('modeCam'),
  camControls: $('camControls'), startCam: $('startCamBtn'), flipCam: $('flipCamBtn'),
  play: $('playBtn'), prev: $('prevFrameBtn'), next: $('nextFrameBtn'),
  speed: $('speedSelect'), sync: $('syncBtn'), reset: $('resetBtn'), clear: $('clearBtn'),
  loop: $('loopToggle'), swap: $('swapToggle'), mirror: $('mirrorToggle'), angleMode: $('angleMode'),
  message: $('message'), rows: $('angleRows'),
  ring: $('scoreRing'), score: $('scoreValue'), scoreNote: $('scoreNote'),
  sampleCount: $('sampleCount'), report: $('reportBtn'), download: $('downloadBtn'), output: $('reportOutput'),
};

/** One "stream" = a video, its overlay canvas and its own pose detector. */
function createStream(prefix) {
  const canvas = $(`${prefix}Canvas`);
  return {
    video: $(`${prefix}Video`),
    canvas,
    ctx: canvas.getContext('2d'),
    stage: $(`${prefix}Stage`),
    placeholder: $(`${prefix}Placeholder`),
    badge: $(`${prefix}Badge`),
    seek: $(`${prefix}Seek`),
    time: $(`${prefix}Time`),
    landmarker: null,
    pose: null,          // latest { image, world } landmarks
    url: null,           // object URL of the loaded file
    mediaStream: null,   // camera MediaStream
    lastVideoTime: -1,
    lastStamp: 0,
    dirty: false,        // force one detection even if time did not change
    mark: 0,             // sync point in seconds
  };
}

const ref = createStream('ref');
const trainee = createStream('trainee');

const state = {
  mode: 'file',          // 'file' | 'camera'
  playing: false,
  facing: 'user',
  cameraRequest: 0,      // cancels stale getUserMedia calls
  offset: 0,             // trainee time minus reference time
  rafId: 0,
  modelsReady: false,
  needsRender: true,
  lastSampleTime: null,
  reportText: '',
  stats: {},
};

const isCamera = () => trainee.mediaStream !== null;
const hasFile = (s) => s.url !== null && s.video.readyState >= 1;
const fileStreams = () => [ref, trainee].filter(hasFile);
const duration = (v) => (Number.isFinite(v.duration) ? v.duration : 0);

function showMessage(text = '') {
  ui.message.textContent = text;
  ui.message.hidden = !text;
}

/* ───────────────────────── 3. Maths ───────────────────────── */

/**
 * Angle ABC in degrees (0–180), measured at vertex b.
 * atan2(|u × v|, u · v) is stable even near 0° and 180°,
 * and works for 2D points (z omitted) and 3D points alike.
 */
function calculateAngle(a, b, c) {
  const ux = a.x - b.x, uy = a.y - b.y, uz = (a.z || 0) - (b.z || 0);
  const vx = c.x - b.x, vy = c.y - b.y, vz = (c.z || 0) - (b.z || 0);
  if (Math.hypot(ux, uy, uz) < 1e-6 || Math.hypot(vx, vy, vz) < 1e-6) return null;

  const cross = Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
  const dot = ux * vx + uy * vy + uz * vz;
  return (Math.atan2(cross, dot) * 180) / Math.PI;
}

/** A landmark counts only if it is confidently visible and inside the picture. */
function isReliable(p) {
  return p && (p.visibility ?? 1) >= MIN_VISIBILITY &&
    p.x >= -0.02 && p.x <= 1.02 && p.y >= -0.02 && p.y <= 1.02;
}

function computeAngles(stream) {
  const angles = {};
  const { pose, video } = stream;
  for (const joint of JOINTS) {
    angles[joint.key] = null;
    if (!pose || !joint.pts.every((i) => isReliable(pose.image[i]))) continue;

    const points = joint.pts.map((i) => {
      if (ui.angleMode.value === '3d' && pose.world) return pose.world[i];
      // Normalised coordinates must be scaled to pixels, or angles get distorted.
      return { x: pose.image[i].x * video.videoWidth, y: pose.image[i].y * video.videoHeight };
    });
    angles[joint.key] = calculateAngle(...points);
  }
  return angles;
}

/** Compare trainee with pro, joint by joint, and derive the overall score. */
function compare(proAngles, traineeAngles) {
  const joints = {};
  let total = 0;
  let count = 0;

  for (const joint of JOINTS) {
    const pro = proAngles[ui.swap.checked ? joint.mirror : joint.key];
    const mine = traineeAngles[joint.key];
    const result = { pro, mine, diff: null, level: 'neutral' };

    if (pro !== null && mine !== null) {
      result.diff = Math.round(mine) - Math.round(pro);   // signed
      const abs = Math.abs(result.diff);
      result.level = abs <= GOOD_DEG ? 'good' : abs <= WARN_DEG ? 'warn' : 'bad';
      total += 1 - Math.min(abs, ZERO_SCORE_DEG) / ZERO_SCORE_DEG;
      count += 1;
    }
    joints[joint.key] = result;
  }

  const score = count >= MIN_JOINTS_FOR_SCORE ? Math.round((total / count) * 100) : null;
  return { joints, score, count };
}

/* ───────────────────────── 4. Model loading ───────────────────────── */

let modelsLoading = false;

async function loadModels() {
  if (modelsLoading) return;
  modelsLoading = true;
  setStatus('loading', 'Loading AI model…');

  try {
    // Dynamic import, so a blocked CDN shows an error instead of a dead page.
    const { FilesetResolver, PoseLandmarker } = await import(`${MP_BASE}/vision_bundle.mjs`);
    const fileset = await FilesetResolver.forVisionTasks(`${MP_BASE}/wasm`);

    const create = (delegate) => PoseLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: MODEL_URL, delegate },
      runningMode: 'VIDEO',
      numPoses: 1,
      minPoseDetectionConfidence: 0.5,
      minPosePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });

    // Two detectors: VIDEO mode tracks across frames, so streams must not share one.
    for (const stream of [ref, trainee]) {
      if (stream.landmarker) continue;
      try {
        stream.landmarker = await create('GPU');
      } catch (gpuError) {
        console.warn('GPU delegate unavailable, using CPU.', gpuError);
        stream.landmarker = await create('CPU');
      }
      stream.dirty = true;
    }

    state.modelsReady = true;
    setStatus('ready', '● AI model ready');
  } catch (error) {
    console.error(error);
    setStatus('error', 'AI model failed to load. Check your connection.');
  } finally {
    modelsLoading = false;
  }
}

function setStatus(kind, text) {
  ui.status.className = `status ${kind}`;
  ui.statusText.textContent = text;
  ui.retry.hidden = kind !== 'error';
}

/* ───────────────────────── 5. Detection loop ───────────────────────── */

function detect(stream) {
  const { video, landmarker } = stream;
  if (!landmarker || video.readyState < 2 || !video.videoWidth || video.seeking) return;
  if (video.currentTime === stream.lastVideoTime && !stream.dirty) return;

  // VIDEO mode requires strictly increasing timestamps, independent of seeking.
  stream.lastStamp = Math.max(performance.now(), stream.lastStamp + 1);

  try {
    const result = landmarker.detectForVideo(video, stream.lastStamp);
    stream.pose = result.landmarks?.[0]
      ? { image: result.landmarks[0], world: result.worldLandmarks?.[0] }
      : null;
    result.close?.();
  } catch (error) {
    console.error('Detection failed:', error);
    stream.pose = null;
  }

  stream.lastVideoTime = video.currentTime;
  stream.dirty = false;
  state.needsRender = true;
}

function loop() {
  detect(ref);
  detect(trainee);
  if (state.playing) keepInSync();
  updateTimeline(ref);
  updateTimeline(trainee);
  if (state.needsRender) render();
  state.rafId = requestAnimationFrame(loop);
}

/* ───────────────────────── 6. Rendering ───────────────────────── */

function render() {
  state.needsRender = false;
  const comparison = compare(computeAngles(ref), computeAngles(trainee));

  drawSkeleton(ref, () => COLORS.pro);
  drawSkeleton(trainee, (keys) => {
    const levels = keys.map((k) => comparison.joints[k].level);
    const worst = ['bad', 'warn', 'good'].find((l) => levels.includes(l));
    return COLORS[worst || 'neutral'];
  });

  updateBadge(ref);
  updateBadge(trainee);
  updateTable(comparison);
  updateScore(comparison);
  recordSample(comparison);
}

function drawSkeleton(stream, colorFor) {
  const { canvas, ctx, video, pose } = stream;
  const w = video.videoWidth;
  const h = video.videoHeight;

  // Resizing clears the canvas and is costly, so only do it when needed.
  if (w && (canvas.width !== w || canvas.height !== h)) {
    canvas.width = w;
    canvas.height = h;
  }
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!pose) return;

  const unit = Math.max(canvas.width, canvas.height) / 220;
  const point = (i) => ({ x: pose.image[i].x * canvas.width, y: pose.image[i].y * canvas.height });

  ctx.lineCap = 'round';
  ctx.lineWidth = Math.max(2, unit);

  for (const [a, b] of BONES) {
    if (!isReliable(pose.image[a]) || !isReliable(pose.image[b])) continue;
    const pa = point(a);
    const pb = point(b);
    ctx.strokeStyle = colorFor(BONE_JOINTS[`${a}-${b}`] || []);
    ctx.beginPath();
    ctx.moveTo(pa.x, pa.y);
    ctx.lineTo(pb.x, pb.y);
    ctx.stroke();
  }

  for (let i = 0; i < pose.image.length; i++) {
    if ((i > 0 && i < 11) || !isReliable(pose.image[i])) continue;   // nose and body
    const joint = JOINTS.find((j) => j.pts[1] === i);
    const p = point(i);
    ctx.fillStyle = colorFor(joint ? [joint.key] : []);
    ctx.beginPath();
    ctx.arc(p.x, p.y, Math.max(2, unit * (joint ? 1.5 : 0.8)), 0, Math.PI * 2);
    ctx.fill();
  }
}

function updateBadge(stream) {
  const active = stream.url !== null || stream.mediaStream !== null;
  const ready = active && state.modelsReady && stream.video.readyState >= 2;
  stream.badge.hidden = !ready || stream.pose !== null;
  stream.badge.textContent = 'No person detected';
}

// Build the table rows once, then only change their text.
const cells = Object.fromEntries(JOINTS.map((joint) => {
  const row = ui.rows.insertRow();
  row.insertCell().textContent = joint.name;
  return [joint.key, [row.insertCell(), row.insertCell(), row.insertCell()]];
}));

function updateTable({ joints }) {
  const deg = (v) => (v === null ? '—' : `${Math.round(v)}°`);
  for (const { key } of JOINTS) {
    const { pro, mine, diff, level } = joints[key];
    const [proCell, mineCell, diffCell] = cells[key];
    proCell.textContent = deg(pro);
    mineCell.textContent = deg(mine);
    diffCell.textContent = diff === null ? '—' : `${diff > 0 ? '+' : ''}${diff}°`;
    diffCell.className = level === 'neutral' ? '' : level;
  }
}

function updateScore({ score, count }) {
  ui.score.textContent = score ?? '—';
  ui.ring.style.setProperty('--p', score ?? 0);
  ui.ring.style.setProperty('--c',
    score === null ? COLORS.neutral : score >= 83 ? COLORS.good : score >= 72 ? COLORS.warn : COLORS.bad);
  ui.scoreNote.textContent = score === null
    ? 'Needs a person visible on both sides.'
    : `Based on ${count} of ${JOINTS.length} joints.`;
}

function updateTimeline(stream) {
  if (!hasFile(stream)) return;
  const d = duration(stream.video);
  const t = stream.video.currentTime;
  const label = `${t.toFixed(2)} / ${d.toFixed(2)} s`;
  if (stream.time.textContent !== label) stream.time.textContent = label;
  if (d && !stream.video.seeking) stream.seek.value = Math.round((t / d) * 1000);
}

/* ───────────────────────── 7. Video sources ───────────────────────── */

/** Detach whatever a stream is showing and free its memory. */
function releaseStream(stream) {
  const { video } = stream;
  video.pause();
  if (stream.mediaStream) {
    stream.mediaStream.getTracks().forEach((track) => track.stop());   // camera light off
    stream.mediaStream = null;
  }
  video.srcObject = null;
  video.removeAttribute('src');
  video.load();
  if (stream.url) {
    URL.revokeObjectURL(stream.url);
    stream.url = null;
  }
  Object.assign(stream, { pose: null, lastVideoTime: -1, mark: 0, dirty: false });
  stream.ctx.clearRect(0, 0, stream.canvas.width, stream.canvas.height);
  stream.stage.style.aspectRatio = '';
  stream.stage.classList.remove('mirrored');
  stream.placeholder.hidden = false;
  stream.seek.value = 0;
  stream.seek.disabled = true;
  stream.time.textContent = '0.00 / 0.00 s';
  state.needsRender = true;
}

function loadFile(stream, file) {
  if (!file) return;
  pauseAll();
  if (stream === trainee) state.cameraRequest++;   // cancel a pending camera start
  releaseStream(stream);
  resetSession();
  showMessage();

  stream.url = URL.createObjectURL(file);
  stream.video.src = stream.url;
  stream.video.load();
  applySpeed();
  updateControls();
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    showMessage('Camera access needs HTTPS (GitHub Pages) or http://localhost.');
    return;
  }
  pauseAll();
  releaseStream(trainee);
  resetSession();
  updateControls();
  showMessage();

  const request = ++state.cameraRequest;
  ui.startCam.disabled = true;

  try {
    const media = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: state.facing, width: { ideal: 1280 }, height: { ideal: 720 } },
    });
    // The user may have switched mode while the permission prompt was open.
    if (request !== state.cameraRequest || state.mode !== 'camera') {
      media.getTracks().forEach((t) => t.stop());
      return;
    }
    trainee.mediaStream = media;
    trainee.video.srcObject = media;
    trainee.placeholder.hidden = true;
    applyMirror();
    media.getVideoTracks()[0].addEventListener('ended', () => {
      if (trainee.mediaStream !== media) return;
      releaseStream(trainee);
      updateControls();
      showMessage('The camera was disconnected.');
    });
    await trainee.video.play();
  } catch (error) {
    if (request !== state.cameraRequest) return;
    const reasons = {
      NotAllowedError: 'Camera permission was denied. Allow it in your browser settings and try again.',
      NotFoundError: 'No camera was found on this device.',
      NotReadableError: 'The camera is in use by another application.',
    };
    showMessage(reasons[error.name] || `Could not start the camera: ${error.message}`);
  } finally {
    ui.startCam.disabled = false;
    updateControls();
  }
}

function setMode(mode) {
  if (state.mode === mode) return;
  state.mode = mode;
  state.cameraRequest++;
  pauseAll();
  releaseStream(trainee);
  resetSession();
  showMessage();

  const camera = mode === 'camera';
  for (const [button, on] of [[ui.modeFile, !camera], [ui.modeCam, camera]]) {
    button.classList.toggle('active', on);
    button.setAttribute('aria-pressed', String(on));
  }
  ui.traineeFileLabel.hidden = camera;
  ui.camControls.hidden = !camera;
  $('traineeScrub').hidden = camera;
  trainee.placeholder.textContent = camera
    ? 'Press “Start camera”, then step back until your whole body is visible.'
    : 'Upload a practice video or switch to the live camera.';
  ui.traineeFile.value = '';
  updateControls();
}

function applyMirror() {
  trainee.stage.classList.toggle('mirrored',
    isCamera() && state.facing === 'user' && ui.mirror.checked);
}

function wireVideo(stream) {
  const { video } = stream;

  video.addEventListener('loadedmetadata', () => {
    stream.placeholder.hidden = true;
    // Let the stage follow the video's shape, within sensible limits.
    const ratio = video.videoWidth / video.videoHeight;
    if (ratio) stream.stage.style.aspectRatio = String(Math.min(Math.max(ratio, 0.75), 2));
    if (stream.url) stream.seek.disabled = false;
    updateControls();
  });

  for (const type of ['loadeddata', 'seeked', 'resize']) {
    video.addEventListener(type, () => { stream.dirty = true; });
  }

  video.addEventListener('error', () => {
    if (!stream.url) return;   // ignore the event caused by clearing the source
    releaseStream(stream);
    updateControls();
    showMessage('This video could not be decoded. Try an MP4 (H.264) or WebM file.');
  });

  video.addEventListener('ended', () => {
    if (!state.playing) return;
    pauseAll();
    if (ui.loop.checked) {
      seekToMarks();
      playAll();
    }
  });

  stream.seek.addEventListener('input', () => {
    pauseAll();
    seekTo(stream, (stream.seek.value / 1000) * duration(video));
  });
}

/* ───────────────────── 8. Playback, sync, stepping ───────────────────── */

function seekTo(stream, time) {
  if (!hasFile(stream)) return;
  const max = duration(stream.video) || time;
  stream.video.currentTime = Math.min(Math.max(time, 0), max);
}

function seekToMarks() {
  fileStreams().forEach((s) => seekTo(s, s.mark));
  state.lastSampleTime = null;
}

async function playAll() {
  const streams = fileStreams();
  if (!streams.length) return;

  // Replaying after the end starts again from the sync point.
  if (streams.some((s) => s.video.ended)) seekToMarks();
  state.offset = trainee.video.currentTime - ref.video.currentTime;
  applySpeed();

  state.playing = true;
  updateControls();
  try {
    await Promise.all(streams.map((s) => s.video.play()));
  } catch (error) {
    if (error.name !== 'AbortError') showMessage(`Playback failed: ${error.message}`);
    pauseAll();
  }
}

function pauseAll() {
  state.playing = false;
  fileStreams().forEach((s) => s.video.pause());
  updateControls();
}

/** While both files play, gently correct any drift between them. */
function keepInSync() {
  if (!hasFile(ref) || !hasFile(trainee)) return;
  const a = ref.video;
  const b = trainee.video;
  if (a.paused || b.paused || a.seeking || b.seeking) return;

  const base = Number(ui.speed.value);
  const drift = b.currentTime - (a.currentTime + state.offset);
  if (Math.abs(drift) > 0.3) {
    seekTo(trainee, a.currentTime + state.offset);
  } else {
    const rate = Math.abs(drift) > 0.04 ? base * (drift > 0 ? 0.95 : 1.05) : base;
    if (b.playbackRate !== rate) b.playbackRate = rate;
  }
}

function applySpeed() {
  const rate = Number(ui.speed.value);
  for (const { video } of [ref, trainee]) {
    video.defaultPlaybackRate = rate;
    video.playbackRate = rate;
  }
}

function stepFrame(direction) {
  pauseAll();
  fileStreams().forEach((s) => seekTo(s, s.video.currentTime + direction * FRAME_STEP));
}

function updateControls() {
  const any = fileStreams().length > 0;
  for (const button of [ui.play, ui.prev, ui.next, ui.sync]) button.disabled = !any;
  ui.reset.disabled = !any && !isCamera();
  ui.play.textContent = state.playing ? '❚❚ Pause' : '▶ Play both';
}

function resetSession() {
  state.stats = Object.fromEntries(JOINTS.map((j) => [j.key, { n: 0, signed: 0, abs: 0, bad: 0 }]));
  state.stats.overall = { n: 0, total: 0 };
  state.lastSampleTime = null;
  state.reportText = '';
  ui.output.textContent = '';
  ui.download.disabled = true;
  ui.sampleCount.textContent = '0 samples recorded';
  state.needsRender = true;
}

function clearAll() {
  pauseAll();
  state.cameraRequest++;
  releaseStream(ref);
  releaseStream(trainee);
  ui.refFile.value = '';
  ui.traineeFile.value = '';
  resetSession();
  showMessage();
  updateControls();
}

/* ───────────────────────── 9. Coaching report ───────────────────────── */

/** Record one sample per 0.1 s of reference footage, only during playback. */
function recordSample({ joints, score }) {
  if (!state.playing || !hasFile(ref) || ref.video.paused) return;
  const t = ref.video.currentTime;
  // Based on video time, so slow motion does not over-weight some frames.
  if (state.lastSampleTime !== null && Math.abs(t - state.lastSampleTime) < SAMPLE_INTERVAL) return;

  let recorded = false;
  for (const { key } of JOINTS) {
    const { diff } = joints[key];
    if (diff === null) continue;
    const s = state.stats[key];
    s.n += 1;
    s.signed += diff;
    s.abs += Math.abs(diff);
    if (Math.abs(diff) > WARN_DEG) s.bad += 1;
    recorded = true;
  }
  if (!recorded) return;

  state.lastSampleTime = t;
  if (score !== null) {
    state.stats.overall.n += 1;
    state.stats.overall.total += score;
  }
  const most = Math.max(...JOINTS.map((j) => state.stats[j.key].n));
  ui.sampleCount.textContent = `${most} samples recorded`;
}

function coachingTip(joint, meanSigned, meanAbs) {
  const [side, part] = joint.name.split(' ');
  const s = side.toLowerCase();
  const deg = Math.round(Math.abs(meanSigned));

  // If errors go both ways, the signed mean cancels out: a timing problem.
  if (Math.abs(meanSigned) < meanAbs * 0.5) {
    return `Your ${s} ${part.toLowerCase()} is off by ${Math.round(meanAbs)}° on average, sometimes too open and ` +
      'sometimes too closed. Check the sync point, then practise the timing in slow motion.';
  }

  const open = meanSigned > 0;   // larger angle than the pro
  const tips = {
    Elbow: open
      ? `Your ${s} arm is ${deg}° straighter than the pro's. Keep a little more bend in the elbow.`
      : `You are bending your ${s} arm ${deg}° more than the pro. Focus on extending it fully during the follow-through.`,
    Shoulder: open
      ? `Your ${s} upper arm is ${deg}° further from your torso than the pro's. Lower the arm and keep it more compact.`
      : `Your ${s} upper arm stays ${deg}° closer to your torso than the pro's. Raise it higher and reach through the movement.`,
    Hip: open
      ? `Your ${s} hip is ${deg}° more open than the pro's. Hinge more at the hips and load before you drive.`
      : `You are folding ${deg}° more at the ${s} hip than the pro. Keep your chest up and drive the hips through.`,
    Knee: open
      ? `Your ${s} leg is ${deg}° straighter than the pro's. Bend the knee more to load and absorb force.`
      : `You are bending your ${s} knee ${deg}° more than the pro. Drive up and extend the leg more.`,
  };
  return tips[part];
}

function buildReport() {
  const rows = JOINTS
    .map((joint) => {
      const s = state.stats[joint.key];
      return s.n >= MIN_SAMPLES
        ? { joint, n: s.n, signed: s.signed / s.n, abs: s.abs / s.n, badShare: (s.bad / s.n) * 100 }
        : null;
    })
    .filter(Boolean)
    .sort((a, b) => b.abs - a.abs);

  if (!rows.length) {
    return null;
  }

  const { overall } = state.stats;
  const lines = [
    'AI SPORTS BIOMECHANICS: COACHING REPORT',
    `Date: ${new Date().toLocaleString()}`,
    `Angle method: ${ui.angleMode.value.toUpperCase()}`,
    overall.n
      ? `Average form accuracy: ${Math.round(overall.total / overall.n)}%`
      : 'Average form accuracy: not enough joints visible',
    '',
    'PRIORITY FIXES',
  ];

  const problems = rows.filter((r) => r.abs > GOOD_DEG).slice(0, 3);
  if (problems.length) {
    problems.forEach((r, i) => {
      lines.push(`${i + 1}. ${r.joint.name}: ${coachingTip(r.joint, r.signed, r.abs)}`);
    });
  } else {
    lines.push(`Great work: every measured joint averaged within ${GOOD_DEG}° of the pro.`);
  }

  lines.push('', 'ALL MEASURED JOINTS (average gap / direction / time in red)');
  for (const r of rows) {
    const signed = Math.round(r.signed);
    lines.push(`- ${r.joint.name}: ${Math.round(r.abs)}° / ${signed > 0 ? '+' : ''}${signed}° / ` +
      `${Math.round(r.badShare)}% (${r.n} samples)`);
  }

  const missing = JOINTS.filter((j) => !rows.some((r) => r.joint === j)).map((j) => j.name);
  if (missing.length) lines.push('', `Not visible long enough to judge: ${missing.join(', ')}.`);
  lines.push('', 'Positive direction = your joint angle is larger (more open) than the pro\'s.',
    'These are single-camera estimates. Confirm changes with a coach, and stop if anything hurts.');
  return lines.join('\n');
}

function generateReport() {
  const text = buildReport();
  state.reportText = text || '';
  ui.download.disabled = !text;
  ui.output.textContent = text ||
    'Not enough data yet. Load both videos (or start the camera), press Play, and let at least a few seconds run.';
}

function downloadReport() {
  if (!state.reportText) return;
  const url = URL.createObjectURL(new Blob([state.reportText], { type: 'text/plain' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = `coaching-report-${new Date().toISOString().slice(0, 10)}.txt`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/* ───────────────────────── 10. Events and start-up ───────────────────────── */

ui.refFile.addEventListener('change', (e) => loadFile(ref, e.target.files[0]));
ui.traineeFile.addEventListener('change', (e) => loadFile(trainee, e.target.files[0]));
ui.modeFile.addEventListener('click', () => setMode('file'));
ui.modeCam.addEventListener('click', () => setMode('camera'));
ui.startCam.addEventListener('click', startCamera);
ui.flipCam.addEventListener('click', () => {
  state.facing = state.facing === 'user' ? 'environment' : 'user';
  if (isCamera()) startCamera();
});

ui.play.addEventListener('click', () => (state.playing ? pauseAll() : playAll()));
ui.prev.addEventListener('click', () => stepFrame(-1));
ui.next.addEventListener('click', () => stepFrame(1));
ui.speed.addEventListener('change', applySpeed);
ui.sync.addEventListener('click', () => {
  pauseAll();
  fileStreams().forEach((s) => { s.mark = s.video.currentTime; });
  resetSession();
  showMessage();
});
ui.reset.addEventListener('click', () => {
  pauseAll();
  seekToMarks();
  resetSession();
});
ui.clear.addEventListener('click', clearAll);
ui.mirror.addEventListener('change', applyMirror);
// Changing how joints are compared makes earlier samples inconsistent.
ui.swap.addEventListener('change', resetSession);
ui.angleMode.addEventListener('change', resetSession);
ui.report.addEventListener('click', generateReport);
ui.download.addEventListener('click', downloadReport);
ui.retry.addEventListener('click', () => {
  // Browsers cache a failed module import, so a reload is the reliable retry.
  window.location.reload();
});

window.addEventListener('pagehide', (event) => {
  state.cameraRequest++;
  pauseAll();
  if (isCamera()) releaseStream(trainee);
  if (event.persisted) return;   // page may come back from the back/forward cache
  cancelAnimationFrame(state.rafId);
  releaseStream(ref);
  releaseStream(trainee);
  ref.landmarker?.close();
  trainee.landmarker?.close();
  ref.landmarker = trainee.landmarker = null;
});

wireVideo(ref);
wireVideo(trainee);
resetSession();
updateControls();
loop();
loadModels();
